"""Check whether the results depend on the split ratio.

Validation stays at 15 percent while the training share changes: 50/15/35,
60/15/25, 70/15/15 (the ratio used in the paper) and 80/15/5. The models are
MambaOut-Base, Swin-S and VMamba-T, which is enough to see whether their order
changes with the ratio. One seed (42) is used, and each model's three-seed
standard deviation is printed beside its results to show how large a difference
must be before it means anything.

Accuracy tends to rise with the training share, but part of that is an artefact:
the test set shrinks at the same time. At 80/15/5 it holds only about 44 images,
so one image is worth more than two points. Every cell therefore has a 95 percent
Wilson interval, which stays valid for small samples and accuracies near 1.

Splits use the same two-step stratified procedure as everywhere else
(random_state=42): first train against the rest, then the rest into validation
and test. The 70/15/15 setting reproduces the paper's split and is checked
against fingerprint 2b435cfea84a8a62 at run time. VMamba-T has to run in the
vmamba environment; results from both environments go into the same files.
"""

import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, aprint, ajson, awrite, build_index, env_info, env_report, fmt_hms,
    register_builder, split_fingerprint,
)
import multiseed as rm  # noqa: E402

SEED = 42
VAL_FRAC = 0.15
RATIOS = [0.50, 0.60, 0.70, 0.80]
MODELS = ["mambaout_base", "swin_small", "vmamba_tiny"]
PAPER_FINGERPRINT = "2b435cfea84a8a62"

# three-seed results of the multi-seed run, printed as the noise floor
TABLE1 = {
    "mambaout_base": {"mean": 89.82, "std": 1.30, "seed42": 89.31},
    "swin_small": {"mean": 84.73, "std": 0.62, "seed42": 85.50},
    "vmamba_tiny": {"mean": 88.30, "std": 0.36, "seed42": 87.79},
}

DISPLAY = {"mambaout_base": "MambaOut-Base", "swin_small": "Swin-S",
           "vmamba_tiny": "VMamba-T"}


def make_ratio_split(root, train_frac, val_frac=VAL_FRAC, seed=SEED):
    """Two-step stratified split with a given training fraction."""
    classes, samples = build_index(root)
    y = np.array([s[1] for s in samples])
    idx = np.arange(len(samples))

    temp_frac = 1.0 - train_frac
    tr_idx, tmp_idx = train_test_split(
        idx, test_size=temp_frac, stratify=y, random_state=seed)
    # inside temp, the test share is test/(val+test)
    test_frac_of_temp = (temp_frac - val_frac) / temp_frac
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=test_frac_of_temp, stratify=y[tmp_idx],
        random_state=seed)
    return {
        "root": os.path.abspath(root), "classes": classes, "samples": samples,
        "train_idx": np.sort(tr_idx), "val_idx": np.sort(val_idx),
        "test_idx": np.sort(test_idx), "y": y,
    }


def wilson(k, n, z=1.96):
    """95 percent Wilson score interval for a proportion, in percent."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (100.0 * max(0.0, centre - half), 100.0 * min(1.0, centre + half))


def kernel_available():
    try:
        import torch  # noqa: F401
        import selective_scan_cuda_oflex  # noqa: F401
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--run-dir", default=os.path.expanduser("~/pv_runs_ratio"))
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--ratios", nargs="*", type=float, default=RATIOS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    rm.EPOCHS = args.epochs
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        from baselines import build_vmamba_tiny
        register_builder("vmamba_tiny", build_vmamba_tiny)
    except Exception:
        pass

    models = list(args.models)
    if "vmamba_tiny" in models and not kernel_available():
        aprint("SKIPPING vmamba_tiny here: fused selective-scan kernel missing.")
        aprint("  Run: ~/miniforge3/envs/vmamba/bin/python splitratio.py \\")
        aprint("           --models vmamba_tiny")
        aprint("")
        models = [m for m in models if m != "vmamba_tiny"]

    # build all splits up front and verify the paper's ratio
    splits = {}
    aprint("=" * 78)
    aprint("SPLIT RATIO SENSITIVITY")
    aprint("=" * 78)
    hdr = "%-12s %8s %8s %8s %10s %16s" % (
        "ratio", "train", "val", "test", "test %", "fingerprint")
    aprint(hdr)
    aprint("-" * len(hdr))
    for tf in args.ratios:
        s = make_ratio_split(args.data, tf)
        splits[tf] = s
        fp = split_fingerprint(s)
        n = len(s["test_idx"])
        tag = ""
        if abs(tf - 0.70) < 1e-9:
            tag = "  MATCHES PAPER" if fp == PAPER_FINGERPRINT else "  *** MISMATCH ***"
        aprint("%-12s %8d %8d %8d %9.1f%% %16s%s"
               % ("%d/15/%d" % (round(tf * 100), round((0.85 - tf) * 100)),
                  len(s["train_idx"]), len(s["val_idx"]), n,
                  100.0 * n / len(s["samples"]), fp, tag))
    aprint("-" * len(hdr))
    aprint("")
    for tf in args.ratios:
        n = len(splits[tf]["test_idx"])
        aprint("  at %d%% train: one test image is worth %.2f accuracy points"
               % (round(tf * 100), 100.0 / n))
    aprint("")

    res_path = os.path.join(args.out_dir, "run_split_ratio_raw.json")
    done = []
    if os.path.isfile(res_path):
        try:
            with open(res_path) as f:
                done = json.load(f).get("runs", [])
        except Exception:
            done = []

    # take the 70/15/15 cells from the multi-seed run instead of retraining them
    if not any(d.get("from_table1") for d in done):
        main_raw = os.path.join(args.out_dir, "multiseedlog.json")
        ext_raw = os.path.join(args.out_dir, "extended", "multiseedlog.json")
        for path in (main_raw, ext_raw):
            if not os.path.isfile(path):
                continue
            try:
                with open(path) as f:
                    runs = json.load(f).get("runs", [])
            except Exception:
                continue
            for r in runs:
                if (r.get("status") == "ok" and r.get("seed") == SEED
                        and r.get("model") in MODELS):
                    if any(d.get("model") == r["model"] and abs(d.get("ratio", 0) - 0.70) < 1e-9
                           for d in done):
                        continue
                    cm = r.get("confusion_matrix") or []
                    ncorr = sum(cm[i][i] for i in range(len(cm))) if cm else None
                    ntot = sum(sum(row) for row in cm) if cm else None
                    done.append({
                        "model": r["model"], "ratio": 0.70, "status": "ok",
                        "test_acc": r["test_acc"], "test_macro_f1": r["test_macro_f1"],
                        "n_test": ntot, "n_correct": ncorr,
                        "from_table1": True, "runtime_s": r.get("runtime_s", 0.0),
                    })
        if done:
            ajson(res_path, {"runs": done})
            aprint("reused %d cells at 70/15/15 from Table 1 (same seed, same split)"
                   % len([d for d in done if d.get("from_table1")]))
            aprint("")

    # estimate
    cal = {}
    for p in (os.path.join(args.out_dir, "calibrate_time.json"),
              os.path.join(args.out_dir, "extended", "calibrate_time.json")):
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    cal.update({k: v.get("epoch_s") for k, v in
                                json.load(f).get("per_model", {}).items()})
            except Exception:
                pass
    PACE = 1.59
    todo = []
    for m in models:
        for tf in args.ratios:
            if any(d.get("model") == m and abs(d.get("ratio") - tf) < 1e-9
                   and d.get("status") == "ok" for d in done):
                continue
            todo.append((m, tf))
    est = 0.0
    for m, tf in todo:
        e = cal.get(m, 15.0)
        # per-epoch cost scales with the training-set size
        scale = len(splits[tf]["train_idx"]) / 608.0
        n_ep = args.epochs + (6 if m == "mambaout_base" else 0)
        est += e * scale * n_ep * 1.10 * PACE

    aprint("runs still to do: %d" % len(todo))
    aprint("ESTIMATED WALL-CLOCK: %s" % fmt_hms(est))
    aprint("")

    if args.report_only:
        todo = []

    log_path = os.path.join(args.out_dir, "run_split_ratio_log.txt")
    lf = open(log_path, "a", encoding="ascii", errors="replace", newline="\n")

    def log(s):
        aprint(s)
        lf.write(s.encode("ascii", "replace").decode("ascii") + "\n")
        lf.flush()

    t0 = time.time()
    for i, (m, tf) in enumerate(todo):
        label = "%s @ %d/15/%d" % (m, round(tf * 100), round((0.85 - tf) * 100))
        log("[%d/%d] %s : starting" % (i + 1, len(todo), label))
        rd = os.path.join(args.run_dir, "%s_r%02d" % (m, round(tf * 100)))
        try:
            r = rm.train_one(m, SEED, splits[tf], device, rd, args.workers, log)
            cm = r.get("confusion_matrix") or []
            ncorr = sum(cm[j][j] for j in range(len(cm))) if cm else None
            ntot = sum(sum(row) for row in cm) if cm else None
            rec = {"model": m, "ratio": tf, "status": "ok",
                   "test_acc": r["test_acc"], "test_macro_f1": r["test_macro_f1"],
                   "n_test": ntot, "n_correct": ncorr,
                   "runtime_s": r["runtime_s"], "from_table1": False}
            log("        DONE acc %.2f%% (%d/%d)  F1 %.4f  %s"
                % (r["test_acc"], ncorr or -1, ntot or -1, r["test_macro_f1"],
                   fmt_hms(r["runtime_s"])))
        except Exception as e:
            log("        FAILED: %s" % str(e)[:150])
            log(traceback.format_exc()[-400:])
            rec = {"model": m, "ratio": tf, "status": "error", "error": str(e)}
            torch.cuda.empty_cache()
        done = [d for d in done
                if not (d.get("model") == m and abs(d.get("ratio") - tf) < 1e-9)]
        done.append(rec)
        ajson(res_path, {"runs": done})

    # report
    L = []

    def emit(s=""):
        aprint(s)
        L.append(s)

    emit("=" * 92)
    emit("SPLIT-RATIO SENSITIVITY - does the model ordering depend on the partition?")
    emit("=" * 92)
    emit("")
    emit(env_report())
    emit("")
    emit("Single seed (%d). Validation fixed at 15 percent." % SEED)
    emit("The 70/15/15 row is the manuscript's own split and its cells are reused")
    emit("from Table 1 rather than retrained (same seed, same partition).")
    emit("")

    h = "%-14s %7s %9s %22s %10s %12s" % (
        "ratio", "n_test", "1 img =", "accuracy [95% Wilson]", "macro F1", "model")
    emit(h)
    emit("-" * len(h))
    for tf in args.ratios:
        n_t = len(splits[tf]["test_idx"])
        for m in MODELS:
            r = next((d for d in done if d.get("model") == m
                      and abs(d.get("ratio", -1) - tf) < 1e-9
                      and d.get("status") == "ok"), None)
            rl = "%d/15/%d" % (round(tf * 100), round((0.85 - tf) * 100))
            if r is None:
                emit("%-14s %7d %9.2f %22s %10s %12s"
                     % (rl, n_t, 100.0 / n_t, "-", "-", DISPLAY.get(m, m)))
                continue
            k = r.get("n_correct")
            n = r.get("n_test") or n_t
            lo, hi = wilson(k, n) if k is not None else (float("nan"), float("nan"))
            emit("%-14s %7d %9.2f %10.2f%% [%.1f-%.1f] %10.4f %12s"
                 % (rl, n, 100.0 / n, r["test_acc"], lo, hi,
                    r["test_macro_f1"], DISPLAY.get(m, m)))
        emit("-" * len(h))
    emit("")

    # ordering analysis
    emit("=" * 92)
    emit("IS THE ORDERING PRESERVED AT EVERY RATIO?")
    emit("=" * 92)
    emit("")
    orderings = {}
    for tf in args.ratios:
        got = []
        for m in MODELS:
            r = next((d for d in done if d.get("model") == m
                      and abs(d.get("ratio", -1) - tf) < 1e-9
                      and d.get("status") == "ok"), None)
            if r:
                got.append((m, r["test_acc"]))
        got.sort(key=lambda t: -t[1])
        orderings[tf] = [g[0] for g in got]
        rl = "%d/15/%d" % (round(tf * 100), round((0.85 - tf) * 100))
        emit("  %-12s %s" % (rl, " > ".join(DISPLAY.get(g[0], g[0]) + " (%.2f)" % g[1]
                                            for g in got)))
    emit("")
    complete = [tf for tf in args.ratios if len(orderings.get(tf, [])) == len(MODELS)]
    if len(complete) >= 2:
        ref_ord = orderings[complete[0]]
        same = all(orderings[tf] == ref_ord for tf in complete)
        emit("Ordering identical at all %d completed ratios: %s"
             % (len(complete), "YES" if same else "NO"))
        if same:
            emit("The conclusion is NOT an artefact of the 70/15/15 choice.")
        else:
            emit("The ordering CHANGES with the partition ratio. That is a")
            emit("finding and must be reported: the ranking is partly an artefact")
            emit("of the chosen split, not a stable property of the models.")
        emit("")
        # overlap check
        emit("Note, however, that ordering alone is not significance. Where the")
        emit("Wilson intervals of two models overlap at a given ratio, their")
        emit("order at that ratio carries no weight.")
    emit("")

    emit("=" * 92)
    emit("READING THE TREND CORRECTLY")
    emit("=" * 92)
    emit("Accuracy generally rises with the training fraction. That is only")
    emit("partly a real data effect. The test partition shrinks at the same")
    emit("time, so the estimate becomes noisier:")
    for tf in args.ratios:
        n_t = len(splits[tf]["test_idx"])
        emit("    %d/15/%-3d  n_test = %3d, one image = %.2f accuracy points"
             % (round(tf * 100), round((0.85 - tf) * 100), n_t, 100.0 / n_t))
    emit("")
    emit("At 80/15/5 a single image moves accuracy by more than two points, and")
    emit("the Wilson interval is correspondingly wide. Differences at that ratio")
    emit("should not be interpreted as improvements.")
    emit("")
    emit("NOISE FLOOR from Table 1 (3 seeds at 70/15/15):")
    for m in MODELS:
        t = TABLE1.get(m)
        if t:
            emit("    %-16s seed42 %.2f, 3-seed mean %.2f +/- %.2f"
                 % (DISPLAY.get(m, m), t["seed42"], t["mean"], t["std"]))
    emit("")
    emit("Any ratio-to-ratio difference smaller than these standard deviations")
    emit("is indistinguishable from ordinary seed noise.")
    emit("")
    emit("Total wall-clock this session: %s" % fmt_hms(time.time() - t0))

    ajson(os.path.join(args.out_dir, "run_split_ratio.json"),
          {"env": env_info(), "seed": SEED, "val_frac": VAL_FRAC,
           "ratios": args.ratios, "orderings": {str(k): v for k, v in orderings.items()},
           "runs": done,
           "split_sizes": {str(tf): {"train": len(splits[tf]["train_idx"]),
                                     "val": len(splits[tf]["val_idx"]),
                                     "test": len(splits[tf]["test_idx"]),
                                     "fingerprint": split_fingerprint(splits[tf])}
                           for tf in args.ratios}})
    awrite(os.path.join(args.out_dir, "run_split_ratio.txt"), "\n".join(L) + "\n")
    aprint("wrote results/run_split_ratio.{txt,json}")
    lf.close()


if __name__ == "__main__":
    main()
