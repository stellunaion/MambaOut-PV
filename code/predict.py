"""Per-image test logits of the checkpoints from multiseed.py, baselines.py and ablation.py.

This covers the 39 multi-seed checkpoints (13 models x 3 seeds), the eight
single-seed ablation checkpoints and Checkpoint A, the original MambaOut-Base
run. In the multi-seed experiment MambaOut-Base used recipe T and every other
model recipe U. Runs from train.py save their own logits, and
analysis.py merges both sources.

Each recomputed accuracy is checked against the value logged during training
and any mismatch is reported. Output: results/predictions.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, PVDataset, aprint, ajson, build_model, env_info, eval_transform,
    load_checkpoint_into, make_split, register_builder, split_fingerprint,
)

EXPECTED_FP = "2b435cfea84a8a62"
HOME = os.path.expanduser("~")
MAIN = ["efficientnet_b0", "resnet50", "vit_small", "swin_small",
        "mambaout_small", "vgg16", "mambaout_base"]
EXT = ["swin_tiny", "vmamba_tiny", "mobilenetv3_l", "convnext_tiny",
       "efficientnetv2_s", "maxvit_tiny"]


def logged_acc():
    out = {}
    for f in (os.path.join(RESULTS, "multiseedlog.json"),
              os.path.join(RESULTS, "extended", "multiseedlog.json")):
        for r in json.load(open(f))["runs"]:
            if r.get("status") == "ok":
                out[(r["model"], r["seed"])] = r["test_acc"]
    for r in json.load(open(os.path.join(RESULTS, "ablationlog.json")))["rows"]:
        out[(r.get("id") or r.get("row_id") or r.get("rid"), 42)] = r.get("test_acc")
    return out


def checkpoints():
    C = []
    for m in MAIN:
        for s in (42, 123, 2024):
            C.append(("ms__%s__s%d" % (m, s), m, s,
                      "%s/pv_runs/%s_seed%d/best.pth" % (HOME, m, s)))
    for m in EXT:
        for s in (42, 123, 2024):
            C.append(("ms__%s__s%d" % (m, s), m, s,
                      "%s/pv_runs_ext/%s_seed%d/best.pth" % (HOME, m, s)))
    abl = "%s/pv_runs_abl" % HOME
    if os.path.isdir(abl):
        for rid in sorted(os.listdir(abl)):
            model = "mambaout_base"
            for k in ("vgg16", "resnet50"):
                if k in rid:
                    model = k
            C.append(("abl__%s__s42" % rid, model, 42, os.path.join(abl, rid, "best.pth")))
    C.append(("ckptA__mambaout_base", "mambaout_base", None,
              os.path.join(HOME, "best_mambaout_opt_solar.pth")))
    return C


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--out", default=os.path.join(RESULTS, "predictions.json"))
    ap.add_argument("--vmamba-only", action="store_true")
    args = ap.parse_args()

    vm = False
    try:
        import baselines as reb
        if reb.kernel_available():
            register_builder("vmamba_tiny", reb.build_vmamba_tiny)
            vm = True
    except Exception:
        pass

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    assert fp == EXPECTED_FP, fp
    device = "cuda"
    ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    files = [os.path.relpath(split["samples"][int(i)][0], split["root"])
             for i in split["test_idx"]]
    labels = [int(split["y"][int(i)]) for i in split["test_idx"]]

    out = {}
    if os.path.isfile(args.out):
        out = json.load(open(args.out)).get("runs", {})
    logged = logged_acc()

    for rid, model, seed, path in checkpoints():
        if rid in out:
            continue
        if (model == "vmamba_tiny") != vm:
            continue
        if not os.path.isfile(path):
            aprint("missing %s" % path)
            continue
        # the VMamba builder refuses pretrained=False; the ImageNet weights it
        # loads are overwritten by the checkpoint immediately below
        net = build_model(model, num_classes=6, pretrained=(model == "vmamba_tiny"))
        miss, unex = load_checkpoint_into(net, path, device="cpu")
        net.to(device).eval()
        L = []
        for x, _ in dl:
            L.append(net(x.to(device)).float().cpu().numpy())
        L = np.concatenate(L)
        acc = float((L.argmax(1) == np.array(labels)).mean() * 100)
        ref = logged.get((model, seed)) if rid.startswith("ms__") else None
        if rid.startswith("abl__"):
            ref = logged.get((rid.split("__")[1], 42))
        if rid.startswith("ckptA"):
            ref = 88.54961832061069
        match = None if ref is None else abs(acc - ref) < 1e-6
        aprint("%-48s acc %6.2f  logged %s  %s  (missing %d unexpected %d)"
               % (rid, acc, "%.2f" % ref if ref is not None else "-",
                  {True: "OK", False: "MISMATCH", None: ""}[match], len(miss), len(unex)))
        out[rid] = {"model": model, "seed": seed, "path": path, "acc": acc,
                    "logged_acc": ref, "match": match,
                    "logits": np.round(L, 5).tolist()}
        del net
        torch.cuda.empty_cache()
        ajson(args.out, {"split_fingerprint": fp, "test_files": files,
                         "test_labels": labels, "classes": split["classes"],
                         "env": env_info(), "runs": out})
    aprint("done: %d checkpoints in %s" % (len(out), args.out))


if __name__ == "__main__":
    main()
