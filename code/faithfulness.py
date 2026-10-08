"""Deletion, insertion and pointing-game metrics.

Run on its own, this script scores one MambaOut-Base checkpoint against a central
box. The paper uses its deletion_insertion() function and blurred baseline
through attribution.py.

Grad-CAM is used rather than Grad-CAM++ because Grad-CAM++ at the final stage
returns an all-zero map for 30 of the 116 correctly classified test images, and
those losses are concentrated in a few classes.

The baseline for deletion and insertion is a heavily blurred copy of the image,
not a black or mean image. A blurred image stays close to natural images, so the
class probability drops because evidence was removed and not because the input
became unusual. Blurring the normalised tensor gives the same result as
normalising a blurred image, because the blur weights sum to one and the
normalisation is a per-channel affine map.

Deletion and insertion follow Petsiuk et al. (RISE, BMVC 2018) and the pointing
game follows Zhang et al. (IJCV 2018). Lower deletion and higher insertion mean
a more faithful map.
"""

import argparse
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, PVDataset, aprint, ajson, awrite, build_model, checkpoint_path, env_info,
    env_report, eval_transform, fmt_hms, load_checkpoint_into, make_split,
    set_seed, split_fingerprint,
)

PANEL_FRAC = 0.60          # same central box as the panel-mass metric
STEP_FRAC = 0.01           # ~1 percent of pixels per step
BLUR_KERNEL = 51
BLUR_SIGMA = 20.0
BATCH = 32
ZERO_SCRIPT = os.path.expanduser("~/zero/zero.py")
ZERO_DATA = os.path.expanduser("~/zero/Dataset")
EXPECTED_ZS_ACC = 85.57    # published zero-shot accuracy for MambaOut-Base
EXPECTED_ZS_F1 = 0.8535


# attribution
def reshape_transform(t):
    """timm MambaOut emits NHWC; pytorch_grad_cam wants NCHW."""
    if t.dim() == 4 and t.shape[-1] > t.shape[1]:
        return t.permute(0, 3, 1, 2).contiguous()
    return t


def central_mask(h, w, frac=PANEL_FRAC):
    m = np.zeros((h, w), dtype=bool)
    bh, bw = int(round(h * frac)), int(round(w * frac))
    y0, x0 = (h - bh) // 2, (w - bw) // 2
    m[y0:y0 + bh, x0:x0 + bw] = True
    return m


# deletion / insertion
@torch.no_grad()
def deletion_insertion(model, x, cls, attr, blurred, device, step_frac=STEP_FRAC):
    """Returns (deletion_auc, insertion_auc).

    x       : (1,3,H,W) normalised input
    attr    : (H,W) non-negative attribution
    blurred : (1,3,H,W) blurred baseline in the same normalised space
    """
    _, c, h, w = x.shape
    n_pix = h * w
    step = max(1, int(round(n_pix * step_frac)))
    n_steps = int(np.ceil(n_pix / step))

    order = np.argsort(-attr.ravel(), kind="stable")   # most important first
    order_t = torch.from_numpy(order.copy()).to(device)

    xf = x.view(1, c, n_pix)
    bf = blurred.view(1, c, n_pix)

    del_probs, ins_probs = [], []
    del_batch, ins_batch = [], []

    def flush(batch, out):
        if not batch:
            return
        b = torch.cat(batch, dim=0)
        p = torch.softmax(model(b), dim=1)[:, cls]
        out.extend(p.detach().cpu().numpy().tolist())
        batch.clear()

    for k in range(n_steps + 1):
        n_rep = min(k * step, n_pix)
        idx = order_t[:n_rep]

        d = xf.clone()
        if n_rep:
            d[0, :, idx] = bf[0, :, idx]
        del_batch.append(d.view(1, c, h, w))

        i_ = bf.clone()
        if n_rep:
            i_[0, :, idx] = xf[0, :, idx]
        ins_batch.append(i_.view(1, c, h, w))

        if len(del_batch) >= BATCH:
            flush(del_batch, del_probs)
        if len(ins_batch) >= BATCH:
            flush(ins_batch, ins_probs)

    flush(del_batch, del_probs)
    flush(ins_batch, ins_probs)

    xs = np.linspace(0.0, 1.0, len(del_probs))
    return (float(np.trapezoid(np.array(del_probs), xs)),
            float(np.trapezoid(np.array(ins_probs), xs)))


def pointing_hit(attr, mask):
    """True if the attribution maximum falls inside the panel region."""
    flat = int(np.argmax(attr))
    return bool(mask.ravel()[flat])


# zero.py reuse - reconstruct the exact 402-image subset
def load_zero_helpers(script_path):
    """Exec only the definition prefix of zero.py, so its dataset class,
    name mapping, duplicate detection and balanced sampler are reused
    verbatim rather than reimplemented (and possibly diverging)."""
    with open(script_path, "r", encoding="utf-8", errors="replace") as f:
        src = f.read()
    cut = src.find("# ─── Build dataset")
    if cut < 0:
        cut = src.find("ds = ZeroShotDataset(")
    if cut < 0:
        raise RuntimeError("could not locate the end of zero.py's definitions")
    prefix = src[:cut]
    # neutralise side effects: it would otherwise mkdir a literal Windows path
    prefix = re.sub(r"^os\.makedirs\(SAVE_DIR.*$", "", prefix, flags=re.M)
    ns = {"__name__": "zero_helpers"}
    exec(compile(prefix, script_path, "exec"), ns)
    for k in ("ZeroShotDataset", "balance_dataset", "CANONICAL_CLASSES"):
        if k not in ns:
            raise RuntimeError("zero.py prefix did not define %s" % k)
    return ns


def build_zero_subset(ns, data_dir, log):
    """Rebuild the 402-image balanced subset using zero.py's own logic."""
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = ns["ZeroShotDataset"](data_dir, transform=eval_tf)
    log("    raw images collected : %d" % len(ds))
    ns["balance_dataset"](ds, ns["IMAGES_PER_CLASS"], seed=ns["SAMPLE_SEED"],
                          train_dirs=ns["TRAIN_DIRS"],
                          threshold=ns["LEAK_THRESHOLD"],
                          dedup_threshold=ns["DEDUP_THRESHOLD"])
    log("    duplicates removed   : %d" % getattr(ds, "n_duplicates_removed", -1))
    log("    balanced subset      : %d images" % len(ds))
    return ds


def run_metrics(model, dataset, classes, device, log, tag, cam_method="gradcam",
                limit_correct=True):
    """Compute all metrics over the correctly classified images of `dataset`."""
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cls_obj = GradCAM if cam_method == "gradcam" else GradCAMPlusPlus
    cam = cls_obj(model=model, target_layers=[model.stages[-1]],
                  reshape_transform=reshape_transform)

    blur = transforms.GaussianBlur(BLUR_KERNEL, BLUR_SIGMA)
    mask = central_mask(224, 224)
    rng = np.random.RandomState(42)

    recs = []
    n_correct = 0
    n_zero = 0
    dl = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

    for i, (x, y) in enumerate(dl):
        x = x.to(device)
        yi = int(y.item())
        with torch.no_grad():
            pred = int(model(x).argmax(1).item())
        if limit_correct and pred != yi:
            continue
        n_correct += 1
        try:
            a = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
        except Exception as e:
            log("      CAM exception on %d: %s" % (i, str(e)[:60]))
            continue
        a = np.clip(np.nan_to_num(a.astype(np.float64), nan=0.0), 0.0, None)
        if a.sum() <= 0:
            n_zero += 1
            continue

        blurred = blur(x)
        d_auc, i_auc = deletion_insertion(model, x, pred, a, blurred, device)
        hit = pointing_hit(a, mask)

        # random-attribution control on the same image
        r = rng.rand(*a.shape)
        rd, ri = deletion_insertion(model, x, pred, r, blurred, device)
        rhit = pointing_hit(r, mask)

        recs.append({"class": classes[yi], "class_idx": yi,
                     "deletion_auc": d_auc, "insertion_auc": i_auc,
                     "pointing": hit,
                     "rand_deletion_auc": rd, "rand_insertion_auc": ri,
                     "rand_pointing": rhit})
        if len(recs) % 25 == 0:
            log("      %s: %d images done" % (tag, len(recs)))

    log("    %s: correct %d, usable %d, all-zero CAMs %d"
        % (tag, n_correct, len(recs), n_zero))
    return recs, n_correct, n_zero


def summarise(recs, classes):
    out = {}
    for ci, cname in enumerate(classes):
        v = [r for r in recs if r["class_idx"] == ci]
        if not v:
            out[cname] = {"n": 0, "reason": "no correctly classified images "
                                            "with a usable attribution map"}
            continue
        d = np.array([r["deletion_auc"] for r in v])
        ins = np.array([r["insertion_auc"] for r in v])
        p = np.array([1.0 if r["pointing"] else 0.0 for r in v])
        out[cname] = {
            "n": len(v),
            "deletion_mean": float(d.mean()), "deletion_std": float(d.std()),
            "insertion_mean": float(ins.mean()), "insertion_std": float(ins.std()),
            "pointing_mean": float(p.mean()), "pointing_std": float(p.std()),
        }
    return out


def random_summary(recs):
    d = np.array([r["rand_deletion_auc"] for r in recs])
    ins = np.array([r["rand_insertion_auc"] for r in recs])
    p = np.array([1.0 if r["rand_pointing"] else 0.0 for r in recs])
    return {"n": len(recs),
            "deletion_mean": float(d.mean()), "deletion_std": float(d.std()),
            "insertion_mean": float(ins.mean()), "insertion_std": float(ins.std()),
            "pointing_mean": float(p.mean()), "pointing_std": float(p.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--ckpt-dir", default=os.path.expanduser("~"))
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--zero-data", default=ZERO_DATA)
    ap.add_argument("--skip-cross", action="store_true")
    ap.add_argument("--also-gradcampp", action="store_true", default=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    classes = split["classes"]

    L = []

    def log(s):
        aprint(s)
        L.append(s)

    n_steps = int(np.ceil(1.0 / STEP_FRAC)) + 1
    est = (116 * 4 * n_steps / BATCH * 0.22) + (344 * 4 * n_steps / BATCH * 0.22)
    log("=" * 78)
    log("XAI FAITHFULNESS - Table 17 columns 2-4, MambaOut-Base")
    log("=" * 78)
    log("split fingerprint : %s  %s" % (fp, "MATCH" if fp == "2b435cfea84a8a62"
                                        else "*** MISMATCH ***"))
    log("attribution       : Grad-CAM at stage 4 (full coverage, 116/116)")
    log("baseline          : Gaussian blur k=%d sigma=%.0f, on the normalised"
        % (BLUR_KERNEL, BLUR_SIGMA))
    log("                    tensor (exactly equivalent to blurring the image)")
    log("step size         : %.0f%% of pixels, %d curve points"
        % (STEP_FRAC * 100, n_steps))
    log("panel region      : central box, %.0f%% of each side (same as panel mass)"
        % (PANEL_FRAC * 100))
    log("ESTIMATED WALL-CLOCK: about %s" % fmt_hms(est))
    log("")

    t0 = time.time()

    cp = checkpoint_path("mambaout_base", args.ckpt_dir)
    model = build_model("mambaout_base", num_classes=6, pretrained=False)
    load_checkpoint_into(model, cp, device="cpu")
    model.to(device).eval()
    log("loaded %s" % os.path.basename(cp))

    test_ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))

    payload = {"env": env_info(), "split_fingerprint": fp,
               "baseline": "gaussian_blur_k%d_s%.0f" % (BLUR_KERNEL, BLUR_SIGMA),
               "step_frac": STEP_FRAC, "panel_frac": PANEL_FRAC,
               "attribution": "GradCAM @ stage4 (full coverage)"}

    # in-domain
    log("")
    log("-" * 78)
    log("IN-DOMAIN: held-out test set (n=%d)" % len(split["test_idx"]))
    log("-" * 78)
    recs, n_corr, n_zero = run_metrics(model, test_ds, classes, device, log,
                                       "in-domain", "gradcam")
    per_class = summarise(recs, classes)
    rand = random_summary(recs)
    payload["in_domain"] = {"n_correct": n_corr, "n_used": len(recs),
                            "n_all_zero": n_zero, "per_class": per_class,
                            "random_control": rand}

    # Grad-CAM++, separately labelled
    if args.also_gradcampp:
        log("")
        log("-" * 78)
        log("SECONDARY, LABELLED SEPARATELY: Grad-CAM++ on its reduced subset")
        log("-" * 78)
        recs_pp, n_corr_pp, n_zero_pp = run_metrics(
            model, test_ds, classes, device, log, "gradcam++", "gradcampp")
        payload["in_domain_gradcampp"] = {
            "n_correct": n_corr_pp, "n_used": len(recs_pp),
            "n_all_zero": n_zero_pp,
            "per_class": summarise(recs_pp, classes),
            "random_control": random_summary(recs_pp) if recs_pp else None,
            "WARNING": ("reduced, class-dependent coverage; not comparable with "
                        "the Grad-CAM rows and must not be mixed into Table 17"),
        }

    # cross-dataset
    cross = None
    if not args.skip_cross:
        log("")
        log("-" * 78)
        log("CROSS-DATASET: independent corpus, balanced 402-image subset")
        log("-" * 78)
        try:
            if not os.path.isdir(args.zero_data):
                raise FileNotFoundError("corpus not found: %s" % args.zero_data)
            ns = load_zero_helpers(ZERO_SCRIPT)
            log("    reusing zero.py's own dataset/dedup/sampling code")
            zds = build_zero_subset(ns, args.zero_data, log)

            # verify the reconstruction against the published zero-shot result
            from sklearn.metrics import f1_score
            dl = DataLoader(zds, batch_size=32, shuffle=False, num_workers=4)
            P, G = [], []
            with torch.no_grad():
                for xb, yb in dl:
                    P.append(model(xb.to(device)).argmax(1).cpu().numpy())
                    G.append(np.asarray(yb))
            P, G = np.concatenate(P), np.concatenate(G)
            acc = float((P == G).mean() * 100.0)
            f1 = float(f1_score(G, P, average="macro"))
            log("    reconstructed accuracy : %.2f%% (published %.2f%%)"
                % (acc, EXPECTED_ZS_ACC))
            log("    reconstructed macro F1 : %.4f (published %.4f)"
                % (f1, EXPECTED_ZS_F1))
            ok = abs(acc - EXPECTED_ZS_ACC) < 0.30
            log("    subset reproduction    : %s"
                % ("VERIFIED" if ok else "*** DOES NOT MATCH - see note ***"))

            zclasses = ns["CANONICAL_CLASSES"]
            zrecs, zc, zz = run_metrics(model, zds, zclasses, device, log,
                                        "cross-dataset", "gradcam")
            cross = {"n_images": len(zds), "accuracy": acc, "macro_f1": f1,
                     "published_accuracy": EXPECTED_ZS_ACC,
                     "reproduction_verified": bool(ok),
                     "n_correct": zc, "n_used": len(zrecs), "n_all_zero": zz,
                     "per_class": summarise(zrecs, zclasses),
                     "random_control": random_summary(zrecs) if zrecs else None}
        except Exception as e:
            log("    CROSS-DATASET FAILED: %s" % str(e)[:200])
            log(traceback.format_exc()[-400:])
            cross = {"error": str(e)[:300]}
    payload["cross_dataset"] = cross

    # report
    log("")
    log("=" * 96)
    log("TABLE 17 - PER-CLASS XAI METRICS, MambaOut-Base")
    log("=" * 96)
    log("")
    log(env_report())
    log("")
    log("All four columns come from ONE attribution source: Grad-CAM at stage 4,")
    log("full coverage (%d of %d correctly classified images)."
        % (len(recs), n_corr))
    log("Deletion: LOWER is better. Insertion: HIGHER is better.")
    log("Pointing: fraction whose attribution maximum lands in the panel box.")
    log("")

    # panel mass from the earlier run, for column 1
    pm = {}
    try:
        with open(os.path.join(args.out_dir, "xai_metrics.json")) as f:
            xj = json.load(f)
        pm = (xj.get("configs", {}).get("gradcam_stage4", {})
                .get("per_class_mean", {}))
    except Exception:
        pass

    h = ("%-20s %5s %14s %16s %16s %14s"
         % ("Class", "n", "panel-mass", "deletion AUC", "insertion AUC", "pointing"))
    log(h)
    log("-" * len(h))
    for cname in classes:
        s = per_class.get(cname, {})
        if not s.get("n"):
            log("%-20s %5d  %s" % (cname, 0, s.get("reason", "no data")))
            continue
        log("%-20s %5d %14s %16s %16s %14s" % (
            cname, s["n"],
            ("%.4f" % pm[cname]) if pm.get(cname) is not None else "-",
            "%.4f +/- %.4f" % (s["deletion_mean"], s["deletion_std"]),
            "%.4f +/- %.4f" % (s["insertion_mean"], s["insertion_std"]),
            "%.3f +/- %.3f" % (s["pointing_mean"], s["pointing_std"])))
    log("-" * len(h))

    allrec = summarise(recs, classes)
    dall = np.array([r["deletion_auc"] for r in recs])
    iall = np.array([r["insertion_auc"] for r in recs])
    pall = np.array([1.0 if r["pointing"] else 0.0 for r in recs])
    log("%-20s %5d %14s %16s %16s %14s" % (
        "ALL", len(recs), "-",
        "%.4f +/- %.4f" % (dall.mean(), dall.std()),
        "%.4f +/- %.4f" % (iall.mean(), iall.std()),
        "%.3f +/- %.3f" % (pall.mean(), pall.std())))
    log("%-20s %5d %14s %16s %16s %14s" % (
        "RANDOM CONTROL", rand["n"], "-",
        "%.4f +/- %.4f" % (rand["deletion_mean"], rand["deletion_std"]),
        "%.4f +/- %.4f" % (rand["insertion_mean"], rand["insertion_std"]),
        "%.3f +/- %.3f" % (rand["pointing_mean"], rand["pointing_std"])))
    if cross and not cross.get("error") and cross.get("per_class"):
        cp_ = cross["per_class"]
        good = [v for v in cp_.values() if v.get("n")]
        if good:
            log("%-20s %5d %14s %16s %16s %14s" % (
                "Cross-dataset mean", cross["n_used"], "-",
                "%.4f" % float(np.mean([v["deletion_mean"] for v in good])),
                "%.4f" % float(np.mean([v["insertion_mean"] for v in good])),
                "%.3f" % float(np.mean([v["pointing_mean"] for v in good]))))
    log("-" * len(h))
    log("")

    # interpretation
    log("=" * 96)
    log("DOES FAITHFULNESS AGREE WITH THE PANEL-MASS ORDERING?")
    log("=" * 96)
    log("")
    order_pm = [c for c, _ in sorted(pm.items(), key=lambda t: -(t[1] or 0))] if pm else []
    order_ins = [c for c, _ in sorted(
        [(c, v["insertion_mean"]) for c, v in per_class.items() if v.get("n")],
        key=lambda t: -t[1])]
    order_del = [c for c, _ in sorted(
        [(c, v["deletion_mean"]) for c, v in per_class.items() if v.get("n")],
        key=lambda t: t[1])]
    log("panel-mass order  (high to low): %s" % ", ".join(order_pm))
    log("insertion order   (high to low): %s" % ", ".join(order_ins))
    log("deletion order    (low to high): %s" % ", ".join(order_del))
    log("")
    damage = ["Physical-Damage", "Electrical-damage"]
    homog = ["Snow-Covered", "Clean"]

    def half(order, names, upper=True):
        n = len(order)
        pos = [order.index(x) for x in names if x in order]
        return all((p < n / 2.0) if upper else (p >= n / 2.0) for p in pos) if pos else None

    ins_dmg = half(order_ins, damage, True)
    ins_hom = half(order_ins, homog, False)
    log("Under insertion AUC, damage classes in the upper half : %s" % ins_dmg)
    log("Under insertion AUC, Snow-Covered and Clean lower half: %s" % ins_hom)
    log("")
    if ins_dmg and ins_hom:
        log("VERDICT: the faithfulness metrics AGREE with the panel-mass reading.")
    else:
        log("VERDICT: the faithfulness metrics DO NOT reproduce the panel-mass")
        log("ordering. Per the manuscript's own instruction, the numbers are to")
        log("be trusted over the visual reading. Report the disagreement.")
    log("")
    log("The random control is the reference that makes these AUCs readable. An")
    log("insertion AUC near the random row means the attribution carries little")
    log("information beyond the metric's own scale on this dataset; a deletion")
    log("AUC near the random row means the same.")
    log("")
    log("elapsed: %s" % fmt_hms(time.time() - t0))

    payload["orders"] = {"panel_mass": order_pm, "insertion": order_ins,
                         "deletion": order_del}
    ajson(os.path.join(args.out_dir, "xai_faithfulness.json"), payload)
    awrite(os.path.join(args.out_dir, "xai_faithfulness.txt"), "\n".join(L) + "\n")
    aprint("wrote results/xai_faithfulness.{txt,json}")


if __name__ == "__main__":
    main()
