"""Provenance records for each candidate corpus, and pairs for visual review.

For every unique image of a candidate corpus the script finds its closest match
in the 869-image training corpus, including horizontally mirrored copies, in
three ways: SHA-256 identity, the best normalised cross-correlation of 64 x 64
greyscale thumbnails, and the best DINOv2 ViT-S/14 cosine similarity.

It then draws a stratified random sample of image pairs in the similarity bands
0.80-0.85, 0.85-0.90, 0.90-0.95, 0.95-0.99 and 0.99 or more, and writes
side-by-side sheets and an annotation file, so the precision of each band can be
judged by eye. Finally it writes, for each threshold, the images that remain
after overlapping ones are removed. transfer.py evaluates those.

Internal de-duplication reuses the helpers of screening.py unchanged.
Runs on the CPU by default.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screening as sc  # noqa: E402
from common import PROVENANCE, aprint, ajson, build_index  # noqa: E402

OUT = PROVENANCE
BANDS = [(0.80, 0.85), (0.85, 0.90), (0.90, 0.95), (0.95, 0.99), (0.99, 1.01)]
PER_BAND = 20
SEED = 7


def corpus_items(name, root):
    """(paths, labels) with labels in the corpus's own convention."""
    if name == "pvsdl":
        paths = [p for p in sc.walk_images(root) if "/.cache/" not in p]
        labels = []
        for p in paths:
            stem = os.path.splitext(os.path.basename(p))[0]
            labels.append(int(stem.rsplit("_", 1)[-1]))
        return paths, np.array(labels), ["Clean", "Soiled"]
    if name == "solarfcd":
        paths, labels = [], []
        cls = ["Electrical_Fault", "Healthy", "Structural_Fault", "Surface_Obstruction"]
        for p in sc.walk_images(root):
            c = os.path.basename(os.path.dirname(p))
            if c in cls:
                paths.append(p); labels.append(cls.index(c))
        return paths, np.array(labels), cls
    paths, labels, _, _ = sc.collect_classed(root)
    return paths, labels, list(sc.CANONICAL)


def dedup(paths):
    hashes = [sc.sha256(p) for p in paths]
    seen, keep0 = set(), []
    for i, h in enumerate(hashes):
        if h not in seen:
            seen.add(h); keep0.append(i)
    D = sc.descriptors([paths[i] for i in keep0])
    nd = sc.near_dup(D, sc.NEAR_THRESHOLD)
    keep = [keep0[k] for k in range(len(keep0)) if not nd[k]]
    return keep, hashes, len(paths) - len(keep0), int(nd.sum())


def nn_arg(Q, R, chunk=256):
    best = np.zeros(Q.shape[0], np.float32); arg = np.zeros(Q.shape[0], int)
    for i in range(0, Q.shape[0], chunk):
        S = Q[i:i + chunk] @ R.T
        arg[i:i + chunk] = S.argmax(1); best[i:i + chunk] = S.max(1)
    return best, arg


def pair_sheet(pairs, path, tile=200):
    rows = len(pairs)
    sheet = Image.new("RGB", (2 * tile + 10, rows * (tile + 18)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for r, pr in enumerate(pairs):
        y = r * (tile + 18)
        for c, p in enumerate((pr["cand"], pr["ref"])):
            try:
                im = Image.open(p).convert("RGB")
                if c == 1 and pr["mirror"]:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                im.thumbnail((tile, tile))
            except Exception:
                im = Image.new("RGB", (tile, tile), (200, 0, 0))
            sheet.paste(im, (c * (tile + 10), y + 18))
        d.text((2, y + 2), "%s  sim %.3f%s" % (pr["id"], pr["sim"], "  (ref mirrored)" if pr["mirror"] else ""),
               fill=(0, 0, 0))
    sheet.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--corpora", nargs="*", default=["handcollected", "pvsdl", "solarfcd"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    roots = {"handcollected": os.path.expanduser("~/pvdata/handcollected"),
             "pvsdl": os.path.expanduser("~/pvdata/pvsdl"),
             "solarfcd": os.path.expanduser("~/screen/SolarFCD/RGB(Augmented)")}
    os.makedirs(os.path.join(OUT, "pairs"), exist_ok=True)

    classes, samples = build_index(args.train)
    ref = [p for p, _ in samples]
    model, tf, ename = sc.build_embedder(args.device)
    cache = os.path.join(OUT, "ref_emb.npz")
    if os.path.isfile(cache):
        z = np.load(cache); Re = z["Re"]
    else:
        Re = np.concatenate([sc.embed(ref, model, tf, args.device, hflip=False),
                             sc.embed(ref, model, tf, args.device, hflip=True)])
        np.savez_compressed(cache, Re=Re)
    ref_hash = {sc.sha256(p): i for i, p in enumerate(ref)}
    Dr = sc.descriptors(ref)
    aprint("reference: %d images (+mirrors), embedder %s" % (len(ref), ename))

    rng = np.random.default_rng(SEED)
    summary = {}
    ann_rows = []
    for name in args.corpora:
        paths, labels, cnames = corpus_items(name, roots[name])
        keep, hashes, n_exact_dup, n_near_dup = dedup(paths)
        up = [paths[i] for i in keep]; ul = labels[keep]
        Q = sc.embed(up, model, tf, args.device)
        es, ea = nn_arg(Q, Re)
        mirror = ea >= len(ref); ea = ea % len(ref)
        Dq = sc.descriptors(up)
        ds = np.zeros(len(up), np.float32); da = np.zeros(len(up), int)
        for i in range(0, len(up), 256):
            C = (Dq[i:i + 256] @ Dr.T) / float(sc.DESC_SIDE ** 2)
            ds[i:i + 256] = C.max(1); da[i:i + 256] = C.argmax(1)
        ex = np.array([hashes[i] in ref_hash for i in keep])
        recs = []
        for k in range(len(up)):
            recs.append({"path": up[k], "label": int(ul[k]), "class": cnames[int(ul[k])],
                         "exact": bool(ex[k]), "desc": float(ds[k]),
                         "desc_ref": os.path.relpath(ref[da[k]], args.train),
                         "emb": float(min(es[k], 1.0)), "emb_ref": os.path.relpath(ref[ea[k]], args.train),
                         "mirror": bool(mirror[k])})
        ajson(os.path.join(OUT, "%s.json" % name),
              {"corpus": name, "root": roots[name], "classes": cnames, "n_files": len(paths),
               "n_exact_internal_dup": n_exact_dup, "n_near_internal_dup": n_near_dup,
               "n_unique": len(up), "embedder": ename, "records": recs})
        flag = {t: float(np.mean((es >= t) | ex | (ds > sc.NEAR_THRESHOLD))) for t in (0.80, 0.85, 0.90, 0.95, 0.99)}
        surv = {}
        for t in (0.80, 0.85, 0.90):
            ok = (es < t) & (~ex) & (ds <= sc.NEAR_THRESHOLD)
            surv[str(t)] = {cnames[c]: int(np.sum(ok & (ul == c))) for c in range(len(cnames))}
        summary[name] = {"n_files": len(paths), "n_unique": len(up), "exact_pct": 100 * float(ex.mean()),
                         "desc_pct": 100 * float(np.mean(ds > sc.NEAR_THRESHOLD)),
                         "emb_pct_090": 100 * float(np.mean(es >= 0.90)),
                         "union_flag_by_threshold": flag, "survivors_by_threshold": surv,
                         "median_nn": float(np.median(np.minimum(es, 1.0)))}
        aprint("%s: %d files, %d unique, exact %.1f%%, desc %.1f%%, emb>=0.90 %.1f%%, median NN %.4f"
               % (name, len(paths), len(up), summary[name]["exact_pct"], summary[name]["desc_pct"],
                  summary[name]["emb_pct_090"], summary[name]["median_nn"]))
        aprint("   survivors at 0.90: %s" % surv["0.9"])
        # validation sample
        for bi, (lo, hi) in enumerate(BANDS):
            cand = np.where((es >= lo) & (es < hi) & (~ex))[0]
            if len(cand) == 0:
                continue
            pick = rng.choice(cand, size=min(PER_BAND, len(cand)), replace=False)
            pairs = []
            for j, k in enumerate(sorted(pick, key=lambda q: es[q])):
                pid = "%s-b%d-%02d" % (name[:4], bi, j)
                pr = {"id": pid, "cand": up[k], "ref": ref[ea[k]], "sim": float(min(es[k], 1.0)),
                      "mirror": bool(mirror[k])}
                pairs.append(pr)
                ann_rows.append({"pair_id": pid, "corpus": name, "band": "%.2f-%.2f" % (lo, min(hi, 1.0)),
                                 "similarity": "%.4f" % pr["sim"], "ref_mirrored": int(pr["mirror"]),
                                 "candidate": up[k], "training_image": os.path.relpath(ref[ea[k]], args.train),
                                 "verdict": ""})
            for s in range(0, len(pairs), 10):
                pair_sheet(pairs[s:s + 10], os.path.join(OUT, "pairs", "%s_band%d_%d.jpg" % (name, bi, s // 10)))
    with open(os.path.join(OUT, "pairs.csv"), "w", newline="", encoding="ascii", errors="replace") as f:
        w = csv.DictWriter(f, fieldnames=list(ann_rows[0].keys()))
        w.writeheader(); w.writerows(ann_rows)
    ajson(os.path.join(OUT, "summary.json"), summary)
    aprint("wrote %s (%d pairs for review)" % (OUT, len(ann_rows)))


if __name__ == "__main__":
    main()
