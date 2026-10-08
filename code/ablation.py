"""Single-seed ablation of the MambaOut-Base training recipe (seed 42).

Rows 1 to 5 each remove one component of the MambaOut-Base recipe and use the
baseline setting instead: the 10-epoch head-only warm-up at lr 1e-3, MixUp with
alpha 0.3, label smoothing of 0.1, the learning rate of 1e-4 (baseline 2e-4) and
the weight decay of 0.01 (baseline 0.05). Rows 6 and 7 give the full recipe to
VGG16 and ResNet-50, and row 8 trains MambaOut-Base from random initialisation.
The reference is the seed-42 run of the multi-seed experiment, which uses the
same model, split and recipe.

Every row here is one seed. The paper repeats rows 1 to 5 with two more
seeds through train.py and tests them against the three-seed reference in
analysis.py, so a single row from this script should not be read as an
effect on its own. All rows use the same data augmentation.
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, aprint, ajson, awrite, env_info, env_report, fmt_hms, make_split,
    split_fingerprint,
)
import multiseed as rm  # noqa: E402

SEED = 42
NOISE_SIGMA = 1.30      # MambaOut-Base seed std, measured in multiseed.py
BASELINE_LR = 2e-4
BASELINE_WD = 0.05

FULL_MAMBAOUT_CFG = {
    "lr": 1e-4, "wd": 0.01, "two_stage": True, "head_lr": 1e-3,
    "head_epochs": 10, "mixup_alpha": 0.3, "label_smoothing": 0.1,
}


def rows():
    """The eight ablation rows (seed 42)."""
    full = dict(FULL_MAMBAOUT_CFG)
    out = []

    # rows 1-5: MambaOut-Base minus one schedule component
    c = dict(full); c["two_stage"] = False; c["head_epochs"] = 0
    out.append(("r1_mambaout_base_no_two_stage", "mambaout_base",
                "MambaOut-B  minus two-stage warmup", c))

    c = dict(full); c["mixup_alpha"] = 0.0
    out.append(("r2_mambaout_base_no_mixup", "mambaout_base",
                "MambaOut-B  minus MixUp", c))

    c = dict(full); c["label_smoothing"] = 0.0
    out.append(("r3_mambaout_base_no_label_smoothing", "mambaout_base",
                "MambaOut-B  minus label smoothing", c))

    c = dict(full); c["lr"] = BASELINE_LR
    out.append(("r4_mambaout_base_baseline_lr", "mambaout_base",
                "MambaOut-B  lr 1e-4 -> 2e-4", c))

    c = dict(full); c["wd"] = BASELINE_WD
    out.append(("r5_mambaout_base_baseline_wd", "mambaout_base",
                "MambaOut-B  wd 0.01 -> 0.05", c))

    # rows 6-7: baselines given the full MambaOut-Base schedule
    out.append(("r6_vgg16_full_schedule", "vgg16",
                "VGG16       + full MambaOut-B schedule", dict(full)))
    out.append(("r7_resnet50_full_schedule", "resnet50",
                "ResNet-50   + full MambaOut-B schedule", dict(full)))

    # row 8: initialisation. Everything identical to the reference except that
    # the backbone starts from random weights instead of ImageNet-1K. This
    # separates architecture from transfer, which the schedule rows cannot.
    c = dict(full)
    c["pretrained"] = False
    out.append(("r8_mambaout_base_random_init", "mambaout_base",
                "MambaOut-B  random init, no ImageNet", c))
    return out


def reference_from_multiseed(out_dir):
    """MambaOut-Base, full schedule, seed 42, from the completed experiment."""
    p = os.path.join(out_dir, "multiseedlog.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as f:
            runs = json.load(f).get("runs", [])
        for r in runs:
            if (r.get("model") == "mambaout_base" and r.get("seed") == SEED
                    and r.get("status") == "ok"):
                return {"test_acc": r["test_acc"], "test_macro_f1": r["test_macro_f1"],
                        "best_epoch": r.get("best_epoch"), "source": "run_multiseed"}
    except Exception:
        pass
    return None


def baseline_from_multiseed(out_dir, model):
    """That model's own seed-42 result under its normal baseline schedule."""
    p = os.path.join(out_dir, "multiseedlog.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as f:
            runs = json.load(f).get("runs", [])
        for r in runs:
            if (r.get("model") == model and r.get("seed") == SEED
                    and r.get("status") == "ok"):
                return r["test_acc"]
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--run-dir", default=os.path.expanduser("~/pv_runs_abl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--only", nargs="*", default=None, help="row ids to run")
    args = ap.parse_args()

    rm.EPOCHS = args.epochs
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    all_rows = rows()
    if args.only:
        all_rows = [r for r in all_rows if r[0] in args.only]

    # estimate
    cal = {}
    cp = os.path.join(args.out_dir, "calibrate_time.json")
    if os.path.isfile(cp):
        try:
            with open(cp) as f:
                cal = {k: v.get("epoch_s") for k, v in
                       json.load(f).get("per_model", {}).items()}
        except Exception:
            pass
    PACE = 1.59   # measured sustained pace vs calibration in multiseed.py
    est = 0.0
    for rid, model, label, cfg in all_rows:
        e = cal.get(model, 15.0)
        est += e * (args.epochs + 0.6 * cfg.get("head_epochs", 0)) * 1.10 * PACE

    aprint("=" * 78)
    aprint("RUN ABLATION")
    aprint("=" * 78)
    aprint("rows to run : %d (single seed %d each)" % (len(all_rows), SEED))
    aprint("ESTIMATED TOTAL WALL-CLOCK: %s" % fmt_hms(est))
    aprint("split fingerprint: %s" % fp)
    aprint("")
    aprint("NOISE FLOOR: MambaOut-Base seed std = %.2f points, so deltas below")
    aprint("  about %.1f points (2 sigma) are NOT interpretable at one seed."
           % (NOISE_SIGMA * 2))
    aprint("")

    ref = reference_from_multiseed(args.out_dir)
    if ref:
        aprint("reference row (MambaOut-B full schedule, seed %d) reused from the"
               % SEED)
        aprint("  multi-seed experiment: %.2f%% acc, %.4f macro F1"
               % (ref["test_acc"], ref["test_macro_f1"]))
    else:
        aprint("WARNING: no reference row found in multiseedlog.json;")
        aprint("  deltas cannot be computed.")
    aprint("")

    res_path = os.path.join(args.out_dir, "ablationlog.json")
    done = []
    if os.path.isfile(res_path):
        try:
            with open(res_path) as f:
                done = json.load(f).get("rows", [])
            aprint("resuming: %d rows already complete" % len(done))
        except Exception:
            done = []

    log_path = os.path.join(args.out_dir, "run_ablation_log.txt")
    lf = open(log_path, "a", encoding="ascii", errors="replace", newline="\n")

    def log(s):
        aprint(s)
        lf.write(s.encode("ascii", "replace").decode("ascii") + "\n")
        lf.flush()

    t0 = time.time()
    for i, (rid, model, label, cfg) in enumerate(all_rows):
        if any(d.get("row_id") == rid and d.get("status") == "ok" for d in done):
            log("[%d/%d] %s : already complete, skipping" % (i + 1, len(all_rows), rid))
            continue
        log("[%d/%d] %s : %s" % (i + 1, len(all_rows), rid, label))
        log("        cfg: lr=%.0e wd=%.3f two_stage=%s mixup=%.2f ls=%.2f"
            % (cfg["lr"], cfg["wd"], cfg["two_stage"], cfg["mixup_alpha"],
               cfg["label_smoothing"]))
        rd = os.path.join(args.run_dir, rid)
        try:
            r = rm.train_one(model, SEED, split, device, rd, args.workers, log, cfg=cfg)
            r["row_id"] = rid
            r["row_label"] = label
            r["cfg"] = cfg
            log("        DONE acc %.2f%%  macro F1 %.4f  (%s)"
                % (r["test_acc"], r["test_macro_f1"], fmt_hms(r["runtime_s"])))
        except Exception as e:
            log("        FAILED: %s" % str(e)[:150])
            log(traceback.format_exc()[-500:])
            r = {"row_id": rid, "row_label": label, "model": model,
                 "status": "error", "error": str(e)}
            torch.cuda.empty_cache()
        done = [d for d in done if d.get("row_id") != rid]
        done.append(r)
        ajson(res_path, {"split_fingerprint": fp, "rows": done})

    total = time.time() - t0

    # report
    L = []

    def emit(s=""):
        aprint(s)
        L.append(s)

    emit("=" * 78)
    emit("ABLATION: BACKBONE vs TRAINING SCHEDULE - held-out test set (n=%d)"
         % len(split["test_idx"]))
    emit("=" * 78)
    emit("")
    emit(env_report())
    emit("")
    emit("Single seed (%d) per row. Split fingerprint %s, identical to every"
         % (SEED, fp))
    emit("other experiment in this study.")
    emit("")
    emit("NOISE FLOOR: the multi-seed experiment measured MambaOut-Base's")
    emit("seed-to-seed std at %.2f accuracy points. A row differing from the" % NOISE_SIGMA)
    emit("reference by less than about %.1f points (2 sigma) is NOT evidence"
         % (NOISE_SIGMA * 2))
    emit("of an effect. The 'verdict' column applies exactly this test.")
    emit("")

    if ref:
        emit("REFERENCE  MambaOut-Base, full schedule, seed %d : %.2f%%  F1 %.4f"
             % (SEED, ref["test_acc"], ref["test_macro_f1"]))
        emit("")

    hdr = "%-40s %9s %9s %9s %14s" % ("row", "acc", "macroF1", "delta", "verdict")
    emit(hdr)
    emit("-" * len(hdr))

    summary = []
    for rid, model, label, cfg in all_rows:
        r = next((d for d in done if d.get("row_id") == rid), None)
        if r is None or r.get("status") != "ok":
            emit("%-40s %9s %9s %9s %14s" % (label, "FAIL", "-", "-", "-"))
            continue
        if ref:
            d = r["test_acc"] - ref["test_acc"]
            verdict = "within noise" if abs(d) < 2 * NOISE_SIGMA else (
                "REAL drop" if d < 0 else "REAL gain")
            ds = "%+.2f" % d
        else:
            d, ds, verdict = None, "-", "-"
        emit("%-40s %8.2f%% %9.4f %9s %14s"
             % (label, r["test_acc"], r["test_macro_f1"], ds, verdict))
        summary.append({"row_id": rid, "label": label, "model": model,
                        "acc": r["test_acc"], "macro_f1": r["test_macro_f1"],
                        "delta_vs_reference": d, "verdict": verdict, "cfg": cfg})
    emit("-" * len(hdr))
    emit("")

    # does MambaOut-Base still lead the convolutional baselines under the same recipe?
    emit("=" * 78)
    emit("DOES MAMBAOUT-BASE STILL LEAD THE CONVOLUTIONAL BASELINES ONCE THOSE")
    emit("BASELINES RECEIVE THE SAME SCHEDULE?")
    emit("=" * 78)
    emit("")
    h2 = "%-32s %12s %14s %12s" % ("model", "own schedule", "full MambaOut sch.", "change")
    emit(h2)
    emit("-" * len(h2))
    verdict_rows = []
    for rid, model in [("r6_vgg16_full_schedule", "vgg16"),
                       ("r7_resnet50_full_schedule", "resnet50")]:
        r = next((d for d in done if d.get("row_id") == rid
                  and d.get("status") == "ok"), None)
        own = baseline_from_multiseed(args.out_dir, model)
        if r is None or own is None:
            emit("%-32s %12s %14s %12s" % (model, "-", "FAIL", "-"))
            continue
        emit("%-32s %11.2f%% %13.2f%% %+11.2f"
             % (model, own, r["test_acc"], r["test_acc"] - own))
        verdict_rows.append((model, own, r["test_acc"]))
    if ref:
        emit("%-32s %11s %13.2f%% %12s" % ("mambaout_base", "-", ref["test_acc"], "-"))
    emit("-" * len(h2))
    emit("")

    if ref and verdict_rows:
        best_base = max(v[2] for v in verdict_rows)
        best_name = [v[0] for v in verdict_rows if v[2] == best_base][0]
        gap = ref["test_acc"] - best_base
        emit("Best convolutional baseline under the full MambaOut-Base schedule:")
        emit("  %s at %.2f%%" % (best_name, best_base))
        emit("MambaOut-Base with the same schedule: %.2f%%" % ref["test_acc"])
        emit("Gap: %+.2f points, against a %.1f-point noise floor."
             % (gap, 2 * NOISE_SIGMA))
        emit("")
        if gap > 2 * NOISE_SIGMA:
            emit("VERDICT: MambaOut-Base STILL LEADS the convolutional baselines")
            emit("after they receive the identical schedule. The advantage is not")
            emit("explained by the schedule alone.")
        elif gap < -2 * NOISE_SIGMA:
            emit("VERDICT: MambaOut-Base DOES NOT LEAD once the convolutional")
            emit("baselines receive the same schedule. The published advantage is")
            emit("attributable to the training schedule, not the backbone. This")
            emit("must be reported plainly; the paper cannot claim otherwise.")
        else:
            emit("VERDICT: INCONCLUSIVE at one seed. The gap (%+.2f) is inside the"
                 % gap)
            emit("%.1f-point noise floor, so these runs cannot separate backbone"
                 % (2 * NOISE_SIGMA))
            emit("from schedule. Report it as unresolved, or spend three seeds on")
            emit("these rows to settle it.")
        emit("")

    emit("SCOPE NOTE: this ablation varies the SCHEDULE only, as specified.")
    emit("The augmentation gap documented in results/protocol_discrepancy.txt")
    emit("(the original MambaOut-Base run used random crop, rotation, grayscale")
    emit("and random erasing, none of which any baseline received) is held")
    emit("constant here, not resolved. All rows use the uniform stated")
    emit("augmentation.")
    emit("")
    emit("Total wall-clock this session: %s" % fmt_hms(total))

    ajson(os.path.join(args.out_dir, "run_ablation.json"),
          {"env": env_info(), "split_fingerprint": fp, "seed": SEED,
           "noise_sigma": NOISE_SIGMA, "reference": ref,
           "rows": summary, "wall_clock_s": total})
    awrite(os.path.join(args.out_dir, "run_ablation.txt"), "\n".join(L) + "\n")
    aprint("wrote results/run_ablation.{txt,json}")
    lf.close()


if __name__ == "__main__":
    main()
