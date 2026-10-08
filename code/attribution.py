"""Attribution audit against the verified panel masks.

The reference region is the verified panel mask, not a fixed central box, and
attribution is compared with each image's own null: a spatially uniform map
puts a share of its mass inside the mask equal to the mask's area, and hits the
mask in the pointing game with the same probability.

The audit covers several checkpoints: Checkpoint A, every seed of MambaOut-Base
under both recipes (Checkpoint B is the recipe-T run with seed 42) and other
architectures. Four methods are compared: Grad-CAM, Grad-CAM++, Score-CAM,
which uses no gradients, and Integrated Gradients with a blurred baseline.
Deletion and insertion AUC use the blurred baseline of faithfulness.py and
a control that orders pixels at random; smoothcontrol.py adds a control of
matched smoothness.

Only correctly classified images are attributed, so the target class is both the
true and the predicted class. GPU memory is capped at 1 GB by default.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faithfulness as xf  # noqa: E402
from common import (PVDataset, aprint, ajson, build_model, eval_transform,  # noqa: E402
                       fmt_hms, load_checkpoint_into, make_split, split_fingerprint,
                       MASKS, RESULTS)

RES = RESULTS
HOME = os.path.expanduser("~")
BOXES = (0.4, 0.5, 0.6, 0.7, 0.8)
IG_STEPS = 32


def target_layer(model, key):
    if key.startswith("mambaout") or key.startswith("convnext") or key.startswith("maxvit"):
        return model.stages[-1]
    if key.startswith("swin"):
        return model.layers[-1]
    if key == "resnet50":
        return model.layer4
    if key == "vgg16":
        return model.features[-2]
    if key == "efficientnet_b0" or key == "efficientnetv2_s":
        return model.conv_head
    raise KeyError(key)


def central_box(frac, n=224):
    m = np.zeros((n, n), bool); b = int(round(n * frac)); o = (n - b) // 2
    m[o:o + b, o:o + b] = True
    return m


def integrated_gradients(model, x, cls, baseline, steps=IG_STEPS):
    alphas = torch.linspace(0, 1, steps + 1, device=x.device)[1:]
    grads = torch.zeros_like(x)
    for s in range(0, steps, 2):                 # small chunks: 1 GB GPU budget
        a = alphas[s:s + 2].view(-1, 1, 1, 1)
        inp = (baseline + a * (x - baseline)).detach().requires_grad_(True)
        out = model(inp)[:, cls].sum()
        g, = torch.autograd.grad(out, inp)
        grads += g.sum(0, keepdim=True)
    ig = (x - baseline) * grads / steps
    a = ig.abs().sum(1)[0]                                   # (H,W) magnitude
    a = transforms.functional.gaussian_blur(a[None, None], 9, 3.0)[0, 0]  # light smoothing
    return a.detach().cpu().numpy().astype(np.float64)


@torch.no_grad()
def score_cam(model, layer, x, cls, chunk=32):
    """Score-CAM (Wang et al., CVPRW 2020), evaluated in channel chunks so that
    the masked copies of the input never exceed a small memory budget. Each
    activation map of the target layer is upsampled to the input size,
    min-max normalised, used to mask the input, and weighted by the softmax
    score of the target class on the masked input."""
    acts = {}
    h = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    model(x)
    h.remove()
    a = xf.reshape_transform(acts["a"])[0]                       # C x h x w
    up = F.interpolate(a[None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0]
    mn = up.flatten(1).min(1)[0][:, None, None]; mx = up.flatten(1).max(1)[0][:, None, None]
    up = torch.where(mx > mn, (up - mn) / (mx - mn + 1e-12), torch.zeros_like(up))
    w = torch.empty(a.shape[0], device=x.device)
    for s in range(0, a.shape[0], chunk):
        m = up[s:s + chunk]
        out = model(x * m[:, None])
        w[s:s + chunk] = torch.softmax(out, 1)[:, cls]
    cam = torch.relu((w[:, None, None] * a).sum(0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy().astype(np.float64)


def region_metrics(a, regions):
    """mass inside each region and pointing-game hit for each region."""
    s = a.sum(); amax = int(np.argmax(a))
    out = {}
    for name, R in regions.items():
        out[name] = {"mass": float(a[R].sum() / s) if s > 0 else float("nan"),
                     "hit": bool(R.ravel()[amax]), "area": float(R.mean())}
    return out


def checkpoints(sel):
    C = []
    for s in (42, 123, 2024):
        C.append(("mambaout_base|T|s%d" % s, "mambaout_base", "%s/pv_runs/mambaout_base_seed%d/best.pth" % (HOME, s)))
        C.append(("mambaout_base|U|s%d" % s, "mambaout_base",
                  "%s/pv_runs_rev/holdout/holdout__mambaout_base__U__s%d/best.pth" % (HOME, s)))
        C.append(("convnext_tiny|U|s%d" % s, "convnext_tiny", "%s/pv_runs_ext/convnext_tiny_seed%d/best.pth" % (HOME, s)))
    C.append(("mambaout_base|A", "mambaout_base", os.path.join(HOME, "best_mambaout_opt_solar.pth")))
    for m, d in (("maxvit_tiny", "pv_runs_ext"), ("swin_small", "pv_runs"), ("resnet50", "pv_runs"),
                 ("vgg16", "pv_runs"), ("mambaout_small", "pv_runs"), ("efficientnet_b0", "pv_runs"),
                 ("swin_tiny", "pv_runs_ext")):
        C.append(("%s|U|s42" % m, m, "%s/%s/%s_seed42/best.pth" % (HOME, d, m)))
    if sel:
        C = [c for c in C if any(s in c[0] for s in sel)]
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--mem-gb", type=float, default=1.0)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=["gradcam", "gradcampp", "scorecam", "ig"])
    ap.add_argument("--scorecam-for", nargs="*", default=["mambaout_base|T|s42", "mambaout_base|U|s42",
                                                           "mambaout_base|A", "convnext_tiny|U|s42"])
    ap.add_argument("--faith", nargs="*", default=["gradcam", "ig"],
                    help="methods for which deletion/insertion AUC is computed")
    args = ap.parse_args()
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    dev = "cuda"
    tot = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb / tot))
    xf.BATCH = 8
    torch.manual_seed(0)

    split = make_split(args.data, verbose=False)
    assert split_fingerprint(split) == "2b435cfea84a8a62"
    classes = split["classes"]
    ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    rv = os.path.join(MASKS, "review.json")
    excl = set(json.load(open(rv)).get("excluded_from_mask_metrics", {})) if os.path.isfile(rv) else set()
    masks = []
    for i in split["test_idx"]:
        rel = os.path.relpath(split["samples"][int(i)][0], split["root"]).replace("\\", "/")
        p = os.path.join(MASKS, os.path.splitext(rel.replace("/", "__"))[0] + ".png")
        masks.append(np.array(Image.open(p)) > 127 if (os.path.isfile(p) and rel not in excl) else None)
    blur = transforms.GaussianBlur(xf.BLUR_KERNEL, xf.BLUR_SIGMA)
    outp = os.path.join(RES, "attribution.json")
    out = json.load(open(outp)) if os.path.isfile(outp) else {}
    rng = np.random.RandomState(42)

    for ck, model_key, path in checkpoints(args.only):
        if not os.path.isfile(path):
            aprint("skip %s (no checkpoint yet)" % ck); continue
        methods = [m for m in args.methods if m != "scorecam" or ck in args.scorecam_for]
        done = out.get(ck, {}).get("methods_done", [])
        todo = [m for m in methods if m not in done]
        if not todo:
            continue
        t0 = time.time()
        net = build_model(model_key, num_classes=6, pretrained=False)
        load_checkpoint_into(net, path, device="cpu"); net.to(dev).eval()
        # attribution needs gradients w.r.t. activations/inputs only; freezing
        # the weights avoids allocating a gradient for every parameter (same maps)
        for p_ in net.parameters():
            p_.requires_grad_(False)
        layer = target_layer(net, model_key)
        cams = {"gradcam": GradCAM, "gradcampp": GradCAMPlusPlus}
        rec = out.get(ck, {"model": model_key, "path": path, "images": {}, "methods_done": []})
        for meth in todo:
            cam = None
            if meth in cams:
                cam = cams[meth](model=net, target_layers=[layer], reshape_transform=xf.reshape_transform)

            n_zero = 0
            for j in range(len(ds)):
                x, y = ds[j]; x = x[None].to(dev)
                with torch.no_grad():
                    pred = int(net(x).argmax(1).item())
                if pred != y:
                    continue
                if meth == "ig":
                    a = integrated_gradients(net, x, y, blur(x))
                elif meth == "scorecam":
                    a = score_cam(net, layer, x, y)
                else:
                    a = cam(input_tensor=x.clone().requires_grad_(True),
                            targets=[ClassifierOutputTarget(y)])[0].astype(np.float64)
                a = np.clip(np.nan_to_num(a, nan=0.0), 0, None)
                ir = rec["images"].setdefault(str(j), {"class": classes[y]})
                if a.sum() <= 0:
                    n_zero += 1; ir[meth] = {"all_zero": True}; continue
                regions = {"box%02d" % int(f * 100): central_box(f) for f in BOXES}
                if masks[j] is not None and masks[j].any():
                    regions["mask"] = masks[j]
                m = {"regions": region_metrics(a, regions)}
                if meth in args.faith:
                    d_auc, i_auc = xf.deletion_insertion(net, x, y, a, blur(x), dev)
                    m["deletion"], m["insertion"] = d_auc, i_auc
                    if "random" not in ir:
                        r = rng.rand(224, 224)
                        rd, ri = xf.deletion_insertion(net, x, y, r, blur(x), dev)
                        ir["random"] = {"deletion": rd, "insertion": ri,
                                        "regions": region_metrics(r, regions)}
                ir[meth] = m
            rec.setdefault("all_zero", {})[meth] = n_zero
            rec["methods_done"].append(meth)
            out[ck] = rec
            ajson(outp, out)
            aprint("%-24s %-9s done (%d all-zero maps)  %s" % (ck, meth, n_zero, fmt_hms(time.time() - t0)))
            if cam is not None:
                try:
                    cam.activations_and_grads.release()   # remove forward/backward hooks
                except Exception:
                    pass
            del cam; torch.cuda.empty_cache()
        del net; torch.cuda.empty_cache()
    aprint("wrote %s" % outp)


if __name__ == "__main__":
    main()
