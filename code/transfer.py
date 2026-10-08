"""Bounded transfer probe on the screened external corpora.

Every trained checkpoint is evaluated on each external corpus, split according
to the provenance records written by provenance.py:

  duplicate   the same photograph as a training-corpus image (byte-identical,
              thumbnail correlation above 0.95, or embedding similarity of at
              least 0.99, which visual review confirmed as the same photo)
  related     embedding similarity between 0.95 and 0.99, usually the same
              installation photographed again
  clean095    no match, similarity below 0.95
  clean090    no match, similarity below 0.90

The authors' external set uses our six classes, so accuracy and per-class
recall are reported directly. PVSDL only labels images as clean or soiled, so
any prediction other than Clean counts as soiled and balanced accuracy is
reported. SolarFCD's four classes are mapped from ours: Clean to Healthy,
Bird-Drop, Dusty and Snow-Covered to Surface_Obstruction, Electrical-Damage to
Electrical_Fault and Physical-Damage to Structural_Fault.

This shows what overlap does to an apparent transfer result. It is not an
external validation, because label conventions differ between corpora and some
classes keep few screened images. GPU memory is capped at 1 GB by default.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (IMAGENET_MEAN, IMAGENET_STD, aprint, ajson, build_model,  # noqa: E402
                       load_checkpoint_into, register_builder, PROVENANCE, RESULTS, local_path)

RES = RESULTS
PROV = PROVENANCE
HOME = os.path.expanduser("~")
SOLAR_MAP = {0: 3, 1: 1, 2: 3, 3: 0, 4: 2, 5: 3}   # ours -> SolarFCD index
# SolarFCD classes in provenance.py order: Electrical_Fault, Healthy,
# Structural_Fault, Surface_Obstruction


def load_corpus(name, cache_dir):
    rec = json.load(open(os.path.join(PROV, "%s.json" % name)))
    R = rec["records"]
    cache = os.path.join(cache_dir, "ext_%s_u8.npy" % name)
    if os.path.isfile(cache):
        X = np.load(cache)
    else:
        X = np.zeros((len(R), 224, 224, 3), np.uint8)
        for i, r in enumerate(R):
            try:
                X[i] = np.asarray(Image.open(local_path(r["path"])).convert("RGB").resize((224, 224), Image.BILINEAR))
            except Exception:
                pass
        np.save(cache, X)
    y = np.array([r["label"] for r in R])
    emb = np.array([r["emb"] for r in R]); ex = np.array([r["exact"] for r in R])
    de = np.array([r["desc"] for r in R])
    flag = ex | (de > 0.95)
    # tiers from the visual validation (Section 5.8): >= 0.99 is the same
    # photograph in every reviewed pair; 0.95-0.99 is mostly the same
    # installation photographed again; below 0.95 no reviewed pair was the
    # same photograph
    groups = {"duplicate": flag | (emb >= 0.99),
              "related": (~flag) & (emb >= 0.95) & (emb < 0.99),
              "clean095": (~flag) & (emb < 0.95),
              "clean090": (~flag) & (emb < 0.90),
              "all": np.ones(len(R), bool)}
    return X, y, groups, rec["classes"]


def checkpoints():
    C = []
    pe = json.load(open(os.path.join(RES, "predictions.json")))["runs"]
    for k, v in pe.items():
        if k.startswith("ms__") or k.startswith("ckptA"):
            C.append((k, v["model"], local_path(v["path"])))
    for s in (42, 123, 2024):
        C.append(("holdout__mambaout_base__U__s%d" % s, "mambaout_base",
                  "%s/pv_runs_rev/holdout/holdout__mambaout_base__U__s%d/best.pth" % (HOME, s)))
    return C


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpora", nargs="*", default=["handcollected", "pvsdl", "solarfcd"])
    ap.add_argument("--mem-gb", type=float, default=1.0)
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
    cache_dir = os.path.join(HOME, "pv_runs_rev", "extcache")
    os.makedirs(cache_dir, exist_ok=True)
    data = {c: load_corpus(c, cache_dir) for c in args.corpora}
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1); std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    outp = os.path.join(RES, "external_probe%s.json" % ("vmamba" if vm else ""))
    out = json.load(open(outp)) if os.path.isfile(outp) else {"runs": {}}
    out["groups"] = {c: {g: int(m.sum()) for g, m in d[2].items()} for c, d in data.items()}
    out["group_class_counts"] = {c: {g: {d[3][k]: int(np.sum(m & (d[1] == k))) for k in range(len(d[3]))}
                                     for g, m in d[2].items()} for c, d in data.items()}
    for key, model, path in checkpoints():
        if key in out["runs"] or (model == "vmamba_tiny") != vm or not os.path.isfile(path):
            continue
        net = build_model(model, num_classes=6, pretrained=(model == "vmamba_tiny"))
        load_checkpoint_into(net, path, device="cpu"); net.to(dev).eval()
        rec = {"model": model}
        for c, (X, y, groups, cls) in data.items():
            P = []
            for s in range(0, len(X), 8):
                x = torch.from_numpy(X[s:s + 8]).permute(0, 3, 1, 2).float() / 255.0
                P.append(net(((x - mean) / std).to(dev)).argmax(1).cpu().numpy())
            P = np.concatenate(P)
            if c == "pvsdl":
                Pm = (P != 1).astype(int)            # 1 = not clean
            elif c == "solarfcd":
                Pm = np.array([SOLAR_MAP[int(p)] for p in P])
            else:
                Pm = P
            g = {}
            for gname, m in groups.items():
                if m.sum() == 0:
                    continue
                acc = float(100 * np.mean(Pm[m] == y[m]))
                rc = {cls[k]: (float(100 * np.mean(Pm[m & (y == k)] == k)) if np.sum(m & (y == k)) else None)
                      for k in range(len(cls))}
                valid = [v for k, v in rc.items() if v is not None and np.sum(m & (y == cls.index(k))) >= 20]
                g[gname] = {"n": int(m.sum()), "acc": acc, "recall": rc,
                            "balanced_acc_n20": float(np.mean(valid)) if valid else None}
            rec[c] = {"groups": g, "pred6": P.tolist()}
        out["runs"][key] = rec
        hc = rec.get("handcollected", {}).get("groups", {})
        aprint("%-44s hand: duplicate %.1f related %.1f clean095 %.1f clean090 %.1f"
               % (key, hc.get("duplicate", {}).get("acc", float("nan")), hc.get("related", {}).get("acc", float("nan")),
                  hc.get("clean095", {}).get("acc", float("nan")), hc.get("clean090", {}).get("acc", float("nan"))))
        del net; torch.cuda.empty_cache()
        ajson(outp, out)
    aprint("done %d checkpoints" % len(out["runs"]))


if __name__ == "__main__":
    main()
