"""Screen a candidate corpus for overlap with the training corpus.

A corpus can only serve as an independent test set if none of its photographs
come from the training data. Nothing is trained here. The script pools the
corpus, maps its folder names onto our six classes and removes internal
duplicates (exact SHA-256 matches, then near copies found by normalised
cross-correlation of 64 x 64 greyscale thumbnails). It then compares every
remaining image with the training corpus in three ways: SHA-256 for
byte-identical copies, thumbnail correlation for re-encoded or resized copies,
and DINOv2 embedding similarity for augmented copies whose bytes all differ.
Training images are embedded together with their horizontal mirrors, because
flipping is the most common augmentation.

The report gives the whole distribution of nearest-neighbour similarity rather
than a count above one threshold, and the number of images left in each class,
with a flag for any class below 20. A corpus is treated as overlapping unless
the evidence shows otherwise.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, aprint, ajson, awrite, env_info, fmt_hms, set_seed  # noqa: E402

CANONICAL = ["Bird-drop", "Clean", "Dusty", "Electrical-damage",
             "Physical-Damage", "Snow-Covered"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
PRIMARY = os.path.expanduser("~/pvdata/Faulty_solar_panel")
DESC_SIDE = 64
NEAR_THRESHOLD = 0.95
EMB_NEAR = 0.90          # permissive: flags anything plausibly the same photo
MIN_PER_CLASS = 20

NAME_MAP = {
    "birddrop": "Bird-drop", "birddrops": "Bird-drop", "bird": "Bird-drop",
    "birddropping": "Bird-drop", "birddroppings": "Bird-drop",
    "clean": "Clean", "cleanpanel": "Clean",
    "dusty": "Dusty", "dust": "Dusty", "dustypanel": "Dusty",
    "electricaldamage": "Electrical-damage", "electrical": "Electrical-damage",
    "electricalfault": "Electrical-damage", "electricfault": "Electrical-damage",
    "physicaldamage": "Physical-Damage", "physical": "Physical-Damage",
    "snowcovered": "Snow-Covered", "snow": "Snow-Covered",
    # SolarFCD's coarser taxonomy. Only the three unambiguous ones are mapped.
    # "Surface_Obstruction" is deliberately NOT mapped: it merges Bird-drop,
    # Dusty and Snow-Covered into a single label, so it cannot be assigned to
    # any one of our six classes without inventing labels.
    "healthy": "Clean",
    "structuralfault": "Physical-Damage",
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def resolve(folder):
    return NAME_MAP.get(norm(folder))


def walk_images(root):
    out = []
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, fn))
    return sorted(out)


def collect_classed(root):
    """Return (paths, labels, mapping_report, unmapped)."""
    items, mapping, unmapped = [], {}, {}
    for dp, _, fns in os.walk(root):
        imgs = [f for f in sorted(fns) if f.lower().endswith(IMG_EXT)]
        if not imgs:
            continue
        folder = os.path.basename(dp)
        cls = resolve(folder)
        if cls is None:
            unmapped[folder] = unmapped.get(folder, 0) + len(imgs)
            continue
        mapping[folder] = cls
        for f in imgs:
            items.append((os.path.join(dp, f), CANONICAL.index(cls)))
    items.sort(key=lambda t: (t[1], os.path.basename(t[0])))
    return ([p for p, _ in items], np.array([l for _, l in items], dtype=int),
            mapping, unmapped)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def descriptor(p, side=DESC_SIDE):
    a = np.asarray(Image.open(p).convert("L").resize((side, side), Image.LANCZOS),
                   dtype=np.float32).ravel()
    a -= a.mean()
    s = a.std()
    return a / s if s > 1e-6 else a


def descriptors(paths, side=DESC_SIDE):
    D = np.zeros((len(paths), side * side), dtype=np.float32)
    for i, p in enumerate(paths):
        try:
            D[i] = descriptor(p, side)
        except Exception:
            pass
    return D


def near_dup(D, thr, side=DESC_SIDE):
    n = D.shape[0]
    dup = np.zeros(n, dtype=bool)
    den = float(side * side)
    for i in range(0, n, 256):
        C = (D[i:i + 256] @ D.T) / den
        for r in range(C.shape[0]):
            g = i + r
            if dup[g]:
                continue
            later = np.where(C[r] > thr)[0]
            dup[later[later > g]] = True
    return dup


def build_embedder(device):
    """Frozen pretrained backbone for augmentation-invariant matching."""
    import timm
    from torchvision import transforms
    for name in ("vit_small_patch14_dinov2.lvd142m", "resnet50.tv_in1k"):
        try:
            m = timm.create_model(name, pretrained=True, num_classes=0)
            m.eval().to(device)
            cfg = timm.data.resolve_data_config({}, model=m)
            size = cfg.get("input_size", (3, 224, 224))[-1]
            tf = transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(cfg.get("mean", (0.485, 0.456, 0.406)),
                                     cfg.get("std", (0.229, 0.224, 0.225))),
            ])
            return m, tf, name
        except Exception:
            continue
    raise RuntimeError("no embedding backbone could be built")


@torch.no_grad()
def embed(paths, model, tf, device, batch=32, hflip=False):
    out = []
    buf = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            im = Image.new("RGB", (224, 224))
        if hflip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        buf.append(tf(im))
        if len(buf) == batch:
            f = model(torch.stack(buf).to(device))
            out.append(torch.nn.functional.normalize(f, dim=1).cpu())
            buf = []
    if buf:
        f = model(torch.stack(buf).to(device))
        out.append(torch.nn.functional.normalize(f, dim=1).cpu())
    return torch.cat(out).numpy().astype(np.float32) if out else np.zeros((0, 1), np.float32)


def nn_max(Q, R, chunk=256):
    best = np.zeros(Q.shape[0], dtype=np.float32)
    for i in range(0, Q.shape[0], chunk):
        best[i:i + chunk] = (Q[i:i + chunk] @ R.T).max(axis=1)
    return best


def hist_lines(vals, lo=0.0, hi=1.0, bins=20, width=44):
    h, edges = np.histogram(vals, bins=bins, range=(lo, hi))
    mx = max(1, h.max())
    out = []
    for i in range(bins):
        bar = "#" * int(round(width * h[i] / mx))
        out.append("  [%.2f-%.2f) %6d |%s" % (edges[i], edges[i + 1], h[i], bar))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--primary", default=PRIMARY)
    ap.add_argument("--out-dir", default=os.path.join(RESULTS, "screening"))
    ap.add_argument("--flat", action="store_true",
                    help="corpus has no class folders (screen overlap only)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    L = []

    def log(s=""):
        aprint(s)
        L.append(s)

    log("=" * 88)
    log("CORPUS SCREENING: %s" % args.name)
    log("=" * 88)
    log("root    : %s" % args.root)
    log("primary : %s" % args.primary)
    log("")

    if args.flat:
        paths = walk_images(args.root)
        labels = np.full(len(paths), -1, dtype=int)
        mapping, unmapped = {}, {}
        log("flat corpus: no class folders, screening overlap only")
    else:
        paths, labels, mapping, unmapped = collect_classed(args.root)
        log("CLASS MAPPING (corpus folder -> canonical)")
        for k in sorted(mapping):
            log("    %-28s -> %s" % (k, mapping[k]))
        if unmapped:
            log("  UNMAPPED FOLDERS (excluded):")
            for k in sorted(unmapped):
                log("    %-28s %d images" % (k, unmapped[k]))
    log("")
    log("images pooled: %d" % len(paths))
    if not paths:
        log("NOTHING TO SCREEN")
        awrite(os.path.join(args.out_dir, "screen_%s.txt" % args.name),
               "\n".join(L) + "\n")
        return

    if not args.flat:
        log("per-class pooled:")
        for ci, c in enumerate(CANONICAL):
            log("    %-20s %d" % (c, int((labels == ci).sum())))
    log("")

    # internal dedup
    log("-" * 88)
    log("INTERNAL DE-DUPLICATION")
    log("-" * 88)
    seen, exact = {}, np.zeros(len(paths), dtype=bool)
    for i, p in enumerate(paths):
        try:
            h = sha256(p)
        except Exception:
            continue
        if h in seen:
            exact[i] = True
        else:
            seen[h] = i
    log("exact duplicates (SHA-256) : %d" % int(exact.sum()))
    k0 = np.where(~exact)[0]
    D0 = descriptors([paths[i] for i in k0])
    nd = near_dup(D0, NEAR_THRESHOLD)
    log("near duplicates (corr>%.2f) : %d" % (NEAR_THRESHOLD, int(nd.sum())))
    keep = k0[~nd]
    log("unique images remaining     : %d of %d" % (len(keep), len(paths)))
    log("")

    kpaths = [paths[i] for i in keep]
    klabels = labels[keep]

    # reference corpus
    ref = walk_images(args.primary)
    log("-" * 88)
    log("OVERLAP WITH PRIMARY CORPUS (%d images)" % len(ref))
    log("-" * 88)

    # (a) exact
    refh = set()
    for p in ref:
        try:
            refh.add(sha256(p))
        except Exception:
            pass
    ex_hit = np.array([sha256(p) in refh if os.path.isfile(p) else False
                       for p in kpaths])
    log("(a) exact SHA-256 matches         : %d of %d (%.1f%%)"
        % (int(ex_hit.sum()), len(kpaths), 100.0 * ex_hit.mean()))

    # (b) descriptor
    Dk = descriptors(kpaths)
    Dr = descriptors(ref)
    den = float(DESC_SIDE * DESC_SIDE)
    dbest = np.zeros(len(kpaths), dtype=np.float32)
    for i in range(0, len(kpaths), 256):
        dbest[i:i + 256] = ((Dk[i:i + 256] @ Dr.T) / den).max(axis=1)
    d_hit = dbest > NEAR_THRESHOLD
    log("(b) descriptor corr > %.2f        : %d of %d (%.1f%%)"
        % (NEAR_THRESHOLD, int(d_hit.sum()), len(kpaths), 100.0 * d_hit.mean()))

    # (c) embedding, augmentation-invariant
    model, tf, ename = build_embedder(device)
    log("(c) embedding backbone           : %s" % ename)
    Qe = embed(kpaths, model, tf, device)
    Re1 = embed(ref, model, tf, device, hflip=False)
    Re2 = embed(ref, model, tf, device, hflip=True)
    Re = np.concatenate([Re1, Re2], axis=0)
    ebest = np.maximum(nn_max(Qe, Re1), nn_max(Qe, Re2))
    # Cosine of unit vectors is mathematically in [-1, 1], but float32
    # accumulation overshoots slightly on near-identical pairs. Unclipped,
    # those values fall outside a (0, 1) histogram range and are silently
    # dropped from the plot and from any threshold arithmetic derived from it,
    # which would understate exactly the concentration at 1.0 that matters.
    ebest = np.clip(ebest, -1.0, 1.0)
    e_hit = ebest > EMB_NEAR
    log("    reference vectors            : %d (originals + mirrors)" % Re.shape[0])
    log("    embedding cosine > %.2f       : %d of %d (%.1f%%)"
        % (EMB_NEAR, int(e_hit.sum()), len(kpaths), 100.0 * e_hit.mean()))
    log("")

    log("NEAREST-NEIGHBOUR EMBEDDING SIMILARITY DISTRIBUTION")
    log("  percentiles: p1 %.4f  p5 %.4f  p25 %.4f  median %.4f"
        % tuple(np.percentile(ebest, [1, 5, 25, 50])))
    log("              p75 %.4f  p95 %.4f  p99 %.4f  max %.4f"
        % tuple(np.percentile(ebest, [75, 95, 99]).tolist() + [float(ebest.max())]))
    for ln in hist_lines(ebest, float(min(0.0, ebest.min())), 1.0):
        log(ln)
    log("")
    frac_high = float((ebest > EMB_NEAR).mean())
    log("  mass above %.2f : %.1f%%" % (EMB_NEAR, 100.0 * frac_high))
    log("  A bimodal distribution with substantial mass near 1.0 indicates the")
    log("  corpus contains the primary corpus's photographs, altered.")
    log("")

    any_hit = ex_hit | d_hit | e_hit
    log("UNION OF ALL THREE MEASURES: %d of %d flagged (%.1f%%)"
        % (int(any_hit.sum()), len(kpaths), 100.0 * any_hit.mean()))
    log("")

    # surviving
    surv = ~any_hit
    log("-" * 88)
    log("SURVIVING EVALUATION SET (overlap removed)")
    log("-" * 88)
    verdict_ok = True
    if args.flat:
        log("total surviving: %d (no class labels; cannot support per-class claims)"
            % int(surv.sum()))
        verdict_ok = False
    else:
        h = "%-20s %10s %10s %10s" % ("class", "pooled", "unique", "surviving")
        log(h)
        log("-" * len(h))
        for ci, c in enumerate(CANONICAL):
            pooled = int((labels == ci).sum())
            uniq = int((klabels == ci).sum())
            s = int((klabels[surv] == ci).sum()) if surv.any() else 0
            flag = "" if s >= MIN_PER_CLASS else "   << below %d" % MIN_PER_CLASS
            if s < MIN_PER_CLASS:
                verdict_ok = False
            log("%-20s %10d %10d %10d%s" % (c, pooled, uniq, s, flag))
        log("-" * len(h))
        log("%-20s %10d %10d %10d" % ("TOTAL", len(paths), len(kpaths),
                                      int(surv.sum())))
    log("")

    log("=" * 88)
    log("VERDICT")
    log("=" * 88)
    contaminated = bool(any_hit.mean() > 0.02)
    if contaminated:
        log("CONTAMINATED. %.1f%% of unique images match the primary corpus."
            % (100.0 * any_hit.mean()))
    else:
        log("No substantial overlap detected by any of the three measures.")
    if verdict_ok and not contaminated:
        log("USABLE: all six classes retain at least %d images." % MIN_PER_CLASS)
    else:
        log("NOT USABLE as a cross-dataset corpus.")
        if not args.flat:
            short = [CANONICAL[ci] for ci in range(6)
                     if int((klabels[surv] == ci).sum()) < MIN_PER_CLASS]
            if short:
                log("  classes below %d surviving images: %s"
                    % (MIN_PER_CLASS, ", ".join(short)))
    log("")
    log("elapsed: %s" % fmt_hms(time.time() - t0))

    payload = {"env": env_info(), "corpus": args.name, "root": args.root,
               "primary": args.primary, "n_pooled": len(paths),
               "n_exact_dup": int(exact.sum()), "n_near_dup": int(nd.sum()),
               "n_unique": len(kpaths),
               "overlap": {"exact": int(ex_hit.sum()),
                           "descriptor": int(d_hit.sum()),
                           "embedding": int(e_hit.sum()),
                           "union": int(any_hit.sum())},
               "embedding_backbone": ename,
               "nn_similarity": {"percentiles": {
                   str(q): float(np.percentile(ebest, q))
                   for q in (1, 5, 25, 50, 75, 95, 99)},
                   "max": float(ebest.max()), "mean": float(ebest.mean()),
                   # raw values retained so figures and threshold sweeps can be
                   # regenerated without recomputing embeddings
                   "values": [round(float(v), 5) for v in ebest],
                   "flagged_fraction_by_threshold": {
                       "%.2f" % t: float((ebest >= t).mean())
                       for t in (0.80, 0.85, 0.90, 0.95, 0.99)}},
               "surviving_per_class": {CANONICAL[ci]:
                                       int((klabels[surv] == ci).sum())
                                       for ci in range(6)} if not args.flat else None,
               "contaminated": contaminated, "usable": bool(verdict_ok and not contaminated),
               "class_mapping": mapping, "unmapped_folders": unmapped}
    ajson(os.path.join(args.out_dir, "screen_%s.json" % args.name), payload)
    awrite(os.path.join(args.out_dir, "screen_%s.txt" % args.name), "\n".join(L) + "\n")
    aprint("wrote results/screening/screen_%s.{txt,json}" % args.name)


if __name__ == "__main__":
    main()
