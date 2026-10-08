"""Test whether the models need the background, without attribution maps.

Every checkpoint is evaluated on each held-out image in three forms: the
original image, the image with the panel region replaced by a heavily blurred
copy (background only), and the image with the background blurred instead
(panel only). The panel region comes from the verified masks. A grey fill at
the ImageNet mean is run as a second replacement, so the result does not rest
on one choice of filler. Central boxes covering 40 to 80 percent of each side
are also run, to compare with a fixed central box.

If a class is still recognised when only the background is left, the model can
recognise it from context. Because this measures the decision itself, the paper
uses it to settle disagreements between attribution methods.

GPU memory is capped at 1 GB by default so the test can run next to training.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (PVDataset, aprint, ajson, build_model, eval_transform,  # noqa: E402
                       load_checkpoint_into, make_split, register_builder,
                       split_fingerprint, IMAGENET_MEAN, IMAGENET_STD, MASKS, RESULTS, local_path)

RES = RESULTS
BLUR = transforms.GaussianBlur(51, 20.0)


def central_box(frac, n=224):
    m = np.zeros((n, n), bool); b = int(round(n * frac)); o = (n - b) // 2
    m[o:o + b, o:o + b] = True
    return m


def load_masks(split):
    """Reviewed masks; images excluded on review return None."""
    rv = os.path.join(MASKS, "review.json")
    excl = set(json.load(open(rv)).get("excluded_from_mask_metrics", {})) if os.path.isfile(rv) else set()
    M = []
    for i in split["test_idx"]:
        rel = os.path.relpath(split["samples"][int(i)][0], split["root"]).replace("\\", "/")
        p = os.path.join(MASKS, os.path.splitext(rel.replace("/", "__"))[0] + ".png")
        M.append(np.array(Image.open(p)) > 127 if (os.path.isfile(p) and rel not in excl) else None)
    return M


def checkpoint_list(R_existing, jobs_dir):
    """(key, model, path) for every checkpoint we can locate on disk."""
    out = []
    for k, v in R_existing.items():
        out.append((k, v["model"], local_path(v["path"])))
    home = os.path.expanduser("~")
    for f in sorted(os.listdir(jobs_dir)):
        if f.startswith("holdout__") and f.endswith(".json"):
            jid = f[:-5]; model = jid.split("__")[1]
            out.append((jid, model, os.path.join(home, "pv_runs_rev", "holdout", jid, "best.pth")))
        if f.startswith("abl__") and f.endswith(".json"):
            jid = f[:-5]
            out.append((jid, "mambaout_base", os.path.join(home, "pv_runs_rev", "abl", jid, "best.pth")))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--mem-gb", type=float, default=1.0)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    dev = "cuda"
    tot = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb / tot))

    vm = False
    try:
        import baselines as reb
        if reb.kernel_available():
            register_builder("vmamba_tiny", reb.build_vmamba_tiny); vm = True
    except Exception:
        pass

    split = make_split(args.data, verbose=False)
    assert split_fingerprint(split) == "2b435cfea84a8a62"
    ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    X = torch.stack([ds[i][0] for i in range(len(ds))])
    Y = np.array([ds[i][1] for i in range(len(ds))])
    masks = load_masks(split)
    have = np.array([m is not None for m in masks])
    regions = {"mask": np.stack([m if m is not None else central_box(0.6) for m in masks])}
    for fr in (0.4, 0.5, 0.6, 0.7, 0.8):
        regions["box%02d" % int(fr * 100)] = np.repeat(central_box(fr)[None], len(ds), 0)
    Xb = torch.stack([BLUR(x) for x in X])
    grey = torch.zeros_like(X)                       # ImageNet mean in normalised space

    pe = json.load(open(os.path.join(RES, "predictions.json")))["runs"]
    cks = checkpoint_list(pe, os.path.join(RES, "jobs"))
    if args.only:
        cks = [c for c in cks if any(s in c[0] for s in args.only)]
    cks = [c for c in cks if (c[1] == "vmamba_tiny") == vm]
    outp = os.path.join(RES, "intervention%s.json" % ("vmamba" if vm else ""))
    out = json.load(open(outp)).get("runs", {}) if os.path.isfile(outp) else {}

    def run(net, inp):
        P = []
        for s in range(0, len(inp), 16):
            P.append(net(inp[s:s + 16].to(dev)).argmax(1).cpu().numpy())
        return np.concatenate(P)

    for key, model, path in cks:
        if key in out or not os.path.isfile(path):
            continue
        net = build_model(model, num_classes=6, pretrained=(model == "vmamba_tiny"))
        load_checkpoint_into(net, path, device="cpu"); net.to(dev).eval()
        rec = {"model": model, "orig": run(net, X).tolist()}
        for rname, R in regions.items():
            Rt = torch.from_numpy(R)[:, None].float()
            for fill_name, F in (("blur", Xb), ("grey", grey)):
                if fill_name == "grey" and rname != "mask":
                    continue
                bg_only = X * (1 - Rt) + F * Rt          # panel removed
                pn_only = X * Rt + F * (1 - Rt)          # background removed
                rec["%s_%s_bgonly" % (rname, fill_name)] = run(net, bg_only).tolist()
                rec["%s_%s_panelonly" % (rname, fill_name)] = run(net, pn_only).tolist()
        out[key] = rec
        acc = lambda p: 100 * np.mean(np.array(p) == Y)
        aprint("%-46s orig %.1f | mask bg-only %.1f panel-only %.1f | box60 bg-only %.1f panel-only %.1f"
               % (key, acc(rec["orig"]), acc(rec["mask_blur_bgonly"]), acc(rec["mask_blur_panelonly"]),
                  acc(rec["box60_blur_bgonly"]), acc(rec["box60_blur_panelonly"])))
        del net; torch.cuda.empty_cache()
        ajson(outp, {"labels": Y.tolist(), "have_mask": have.tolist(),
                     "mask_area": [float(r.mean()) for r in regions["mask"]], "runs": out})
    aprint("done: %d checkpoints; masks available for %d / %d images" % (len(out), have.sum(), len(have)))


if __name__ == "__main__":
    main()
