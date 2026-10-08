"""Random control of matched smoothness for the deletion and insertion curves.

The control in attribution.py removes pixels in a random order, which turns the
image into scattered noise. That is far from anything the model was trained on,
so the class probability falls faster than under any smooth deletion and comes
back more slowly under insertion. A fair reference for a Grad-CAM map, which is
a 7 x 7 map upsampled to the image, is a random map of the same smoothness:
uniform noise on a 7 x 7 grid, upsampled the same way.

For each correctly classified test image the script recomputes Grad-CAM and
measures deletion and insertion AUC for Grad-CAM and for the random map, with
the blurred baseline and step size of attribution.py, so the two are directly
comparable. It runs on the CPU, or on a capped GPU with --device cuda, and saves
its progress every few images. Output: results/smoothcontrol.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faithfulness as xf  # noqa: E402
import attribution as xr  # noqa: E402
from common import (PVDataset, aprint, ajson, build_model, eval_transform, fmt_hms,  # noqa: E402
                       load_checkpoint_into, make_split, RESULTS)

RES = RESULTS
OUT = os.path.join(RES, "smoothcontrol.json")


def smooth_map(grid, side=224):
    """Upsample a coarse random grid bilinearly, as Grad-CAM upsamples its map."""
    r = torch.from_numpy(grid)[None, None].float()
    return F.interpolate(r, size=(side, side), mode="bilinear", align_corners=False)[0, 0].double().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--only", nargs="*", default=["convnext_tiny|U|s42", "mambaout_base|U|s42"])
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.2, help="per-process cap on the GPU")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = args.device
    if dev.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from torchvision import transforms

    split = make_split(args.data, verbose=False)
    ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    classes = split["classes"]
    blur = transforms.GaussianBlur(xf.BLUR_KERNEL, xf.BLUR_SIGMA)
    out = json.load(open(OUT)) if os.path.isfile(OUT) else {}
    out["_meta"] = {"step_frac": args.step, "control": "uniform noise on a 7x7 grid, bilinear upsampling to 224",
                    "baseline": "gaussian_blur_k%d_s%.0f" % (xf.BLUR_KERNEL, xf.BLUR_SIGMA)}

    for sel in args.only:
        for ck, model_key, path in xr.checkpoints([sel]):
            rec = out.setdefault(ck, {"images": {}})
            if rec.get("complete"):
                continue
            t0 = time.time()
            net = build_model(model_key, num_classes=6, pretrained=False)
            load_checkpoint_into(net, path, device="cpu"); net.to(dev).eval()
            for p_ in net.parameters():
                p_.requires_grad_(False)
            cam = GradCAM(model=net, target_layers=[xr.target_layer(net, model_key)],
                          reshape_transform=xf.reshape_transform)
            rng = np.random.RandomState(7)
            for j in range(len(ds)):
                r_ = rng.rand(7, 7)             # draw for every image so the control is order-independent
                if str(j) in rec["images"]:
                    continue
                x, y = ds[j]; x = x[None].to(dev)
                with torch.no_grad():
                    if int(net(x).argmax(1).item()) != y:
                        continue
                a = cam(input_tensor=x.clone().requires_grad_(True), targets=[ClassifierOutputTarget(y)])[0]
                a = np.clip(np.nan_to_num(a.astype(np.float64)), 0, None)
                if a.sum() <= 0:
                    continue
                s = smooth_map(r_)
                b = blur(x)
                gd, gi = xf.deletion_insertion(net, x, y, a, b, dev, step_frac=args.step)
                sd, si = xf.deletion_insertion(net, x, y, s, b, dev, step_frac=args.step)
                rec["images"][str(j)] = {"class": classes[y], "gradcam": [gd, gi], "smooth_random": [sd, si]}
                if len(rec["images"]) % 5 == 0:
                    ajson(OUT, out)
                    aprint("%s  %d images  %s" % (ck, len(rec["images"]), fmt_hms(time.time() - t0)))
            rec["complete"] = True
            ajson(OUT, out)
            aprint("%s complete: %d images  %s" % (ck, len(rec["images"]), fmt_hms(time.time() - t0)))
            try:
                cam.activations_and_grads.release()
            except Exception:
                pass


if __name__ == "__main__":
    main()
