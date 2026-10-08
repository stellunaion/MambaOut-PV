"""Retrain each model with three seeds (42, 123 and 2024).

Only training randomness changes between seeds. The data split is not reseeded:
train_test_split keeps random_state=42 in every run, so all runs see the same
608/130/131 partition. The seed controls the initial weights of the new
classification head, the order of the data, dropout and drop-path, augmentation
and MixUp.

Training uses AdamW with a cosine schedule over 100 epochs, batch size 8 and a
class-weighted cross-entropy loss, w_c = N / (C * N_c) on the training split.
Baselines use lr 2e-4 and weight decay 0.05. In this experiment MambaOut-Base
used lr 1e-4, weight decay 0.01, a 10-epoch head-only warm-up at lr 1e-3, then
full fine-tuning with MixUp (alpha 0.3) and label smoothing 0.1; the paper calls
this recipe T. Training images are resized to 256, randomly cropped
to 224, flipped horizontally and vertically and colour-jittered (0.2, 0.2, 0.2);
evaluation images are resized to 224. Every model starts from ImageNet-1K
weights and trains in fp32.

The checkpoint with the best validation accuracy, ties broken by validation
macro F1, is evaluated once on the test split.

A resume checkpoint with optimiser, scheduler and RNG state is written after
every epoch, so a crashed run continues where it stopped when the script is
started again. A model that fails to build or train is logged and skipped.
"""

import argparse
import json
import os
import random
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, REFERENCE_RESULTS, PVDataset, aprint, ajson, awrite, build_model,
    class_weights, count_params_m, dump_split_indices, env_info, env_report,
    eval_transform, fmt_hms, make_split, seed_worker, set_seed,
    split_fingerprint, split_report, train_transform,
)

MODELS = ["efficientnet_b0", "resnet50", "vit_small", "swin_small",
          "mambaout_small", "vgg16", "mambaout_base"]
SEEDS = [42, 123, 2024]
EPOCHS = 100
BATCH = 8


def model_cfg(key):
    """Per-model optimisation settings, exactly as in the manuscript."""
    if key == "mambaout_base":
        return {"lr": 1e-4, "wd": 0.01, "two_stage": True, "head_lr": 1e-3,
                "head_epochs": 10, "mixup_alpha": 0.3, "label_smoothing": 0.1}
    return {"lr": 2e-4, "wd": 0.05, "two_stage": False, "head_lr": None,
            "head_epochs": 0, "mixup_alpha": 0.0, "label_smoothing": 0.0}


def mixup_batch(x, y, alpha, generator=None):
    """Standard MixUp. Returns mixed input, both label sets and lambda, so the
    loss stays a weighted sum of two class-weighted CE terms; this preserves
    both the class weighting and the label smoothing."""
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[perm], y, y[perm], lam


def set_head_only(model, on):
    """Freeze/unfreeze everything except the classifier head."""
    for p in model.parameters():
        p.requires_grad = not on
    head = None
    try:
        head = model.get_classifier()
    except Exception:
        head = None
    if head is not None:
        for p in head.parameters():
            p.requires_grad = True
    else:
        for n, p in model.named_parameters():
            if n.startswith("head") or n.startswith("classifier") or n.startswith("fc"):
                p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    P, G = [], []
    for x, y in loader:
        out = model(x.to(device, non_blocking=True))
        P.append(out.argmax(1).cpu().numpy())
        G.append(y.numpy())
    P, G = np.concatenate(P), np.concatenate(G)
    return (float((P == G).mean() * 100.0),
            float(f1_score(G, P, average="macro")), P, G)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(s):
    try:
        random.setstate(s["python"])
        np.random.set_state(s["numpy"])
        torch.set_rng_state(s["torch"])
        if s.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(s["cuda"])
    except Exception as e:
        aprint("    WARN: could not restore RNG state (%s); continuing" % str(e)[:50])


def train_one(key, seed, split, device, run_dir, workers, log, cfg=None):
    """Train one (model, seed) run. Returns a result dict.

    cfg overrides the per-model schedule settings; ablation.py uses this to
    switch individual components on and off. Defaults to the manuscript recipe.
    """
    cfg = dict(cfg) if cfg is not None else model_cfg(key)
    os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pth")
    best_path = os.path.join(run_dir, "best.pth")

    set_seed(seed)

    g = torch.Generator()
    g.manual_seed(seed)
    train_ds = PVDataset(split["samples"], split["train_idx"], train_transform(224))
    val_ds = PVDataset(split["samples"], split["val_idx"], eval_transform(224))
    test_ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                          num_workers=workers, pin_memory=True,
                          worker_init_fn=seed_worker, generator=g,
                          persistent_workers=workers > 0)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False,
                        num_workers=max(2, workers // 2), pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False,
                         num_workers=max(2, workers // 2), pin_memory=True)

    # cfg may switch off ImageNet initialisation (used by the pretraining
    # ablation row); everything else about the run is unchanged
    model = build_model(key, num_classes=6,
                        pretrained=cfg.get("pretrained", True)).to(device)
    params_m = count_params_m(model)

    w = class_weights(split, device)
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["label_smoothing"])
    # the head-only warmup stage never uses MixUp or label smoothing
    criterion_head = nn.CrossEntropyLoss(weight=w)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    start_epoch = 0
    head_done = not cfg["two_stage"]
    best_val, best_val_f1 = -1.0, -1.0
    history = []

    # resume
    if os.path.isfile(last_path):
        try:
            ck = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start_epoch = ck["epoch"] + 1
            best_val = ck.get("best_val", -1.0)
            best_val_f1 = ck.get("best_val_f1", -1.0)
            head_done = ck.get("head_done", head_done)
            history = ck.get("history", [])
            restore_rng(ck.get("rng", {}))
            log("    resumed from epoch %d" % start_epoch)
        except Exception as e:
            log("    WARN: resume failed (%s); restarting run" % str(e)[:60])
            start_epoch = 0

    # stage 1: head-only warmup (MambaOut-Base only)
    if cfg["two_stage"] and not head_done:
        log("    stage 1: head-only, %d epochs, lr=%.0e" % (cfg["head_epochs"], cfg["head_lr"]))
        trainable = set_head_only(model, True)
        opt_h = torch.optim.AdamW(trainable, lr=cfg["head_lr"], weight_decay=cfg["wd"])
        for ep in range(cfg["head_epochs"]):
            model.train()
            for x, y in train_dl:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                opt_h.zero_grad(set_to_none=True)
                loss = criterion_head(model(x), y)
                loss.backward()
                opt_h.step()
        set_head_only(model, False)
        head_done = True
        # optimizer/scheduler for stage 2 start fresh over the full network
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                weight_decay=cfg["wd"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        va, vf, _, _ = evaluate(model, val_dl, device)
        log("    stage 1 done: val acc %.2f%% F1 %.4f" % (va, vf))

    # stage 2 / main training
    use_mixup = cfg["mixup_alpha"] > 0
    t_run = time.time()
    for ep in range(start_epoch, EPOCHS):
        model.train()
        tot_loss, nb = 0.0, 0
        for x, y in train_dl:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_mixup:
                xm, ya, yb, lam = mixup_batch(x, y, cfg["mixup_alpha"])
                out = model(xm)
                loss = lam * criterion(out, ya) + (1.0 - lam) * criterion(out, yb)
            else:
                loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()

        va, vf, _, _ = evaluate(model, val_dl, device)
        history.append({"epoch": ep, "train_loss": tot_loss / max(nb, 1),
                        "val_acc": va, "val_f1": vf,
                        "lr": float(opt.param_groups[0]["lr"])})

        improved = (va > best_val) or (va == best_val and vf > best_val_f1)
        if improved:
            best_val, best_val_f1 = va, vf
            torch.save({"model": model.state_dict(), "epoch": ep,
                        "val_acc": va, "val_f1": vf}, best_path)

        # full resume checkpoint every epoch
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep,
                    "best_val": best_val, "best_val_f1": best_val_f1,
                    "head_done": head_done, "history": history,
                    "rng": rng_state()}, last_path)

        if (ep + 1) % 20 == 0 or ep == EPOCHS - 1:
            log("    epoch %3d/%d  loss %.4f  val %.2f%%  best %.2f%%  (%s elapsed)"
                % (ep + 1, EPOCHS, tot_loss / max(nb, 1), va, best_val,
                   fmt_hms(time.time() - t_run)))

    # final held-out evaluation using the best-validation checkpoint
    if os.path.isfile(best_path):
        ck = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        best_epoch = ck.get("epoch", -1)
    else:
        best_epoch = -1
    acc, f1, P, G = evaluate(model, test_dl, device)
    per_class_f1 = f1_score(G, P, average=None).tolist()
    cm = confusion_matrix(G, P).tolist()

    # last.pth is only needed for crash resume; drop it once the run is done
    try:
        os.remove(last_path)
    except Exception:
        pass

    del model, opt
    torch.cuda.empty_cache()

    return {"status": "ok", "model": key, "seed": seed,
            "test_acc": acc, "test_macro_f1": f1,
            "best_val_acc": best_val, "best_val_f1": best_val_f1,
            "best_epoch": best_epoch, "params_m": params_m,
            "per_class_f1": per_class_f1, "confusion_matrix": cm,
            "runtime_s": time.time() - t_run, "history": history}


def main():
    global EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--run-dir", default=os.path.expanduser("~/pv_runs"),
                    help="checkpoints live on the Linux fs, not the 9p mount")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    EPOCHS = args.epochs

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.run_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)

    # estimate the total run time before starting
    cal_path = os.path.join(args.out_dir, "calibrate_time.json")
    per_epoch = {}
    if os.path.isfile(cal_path):
        try:
            with open(cal_path) as f:
                cal = json.load(f)
            for k, v in cal.get("per_model", {}).items():
                if "epoch_s" in v:
                    per_epoch[k] = v["epoch_s"]
        except Exception:
            pass
    est = 0.0
    for k in args.models:
        e = per_epoch.get(k, 15.0)
        n_ep = EPOCHS + (model_cfg(k)["head_epochs"] * 0.6)
        est += e * n_ep * len(args.seeds)
    est *= 1.10   # per-epoch checkpoint writes

    aprint("=" * 78)
    aprint("RUN MULTISEED")
    aprint("=" * 78)
    aprint("models : %s" % ", ".join(args.models))
    aprint("seeds  : %s" % ", ".join(str(s) for s in args.seeds))
    aprint("runs   : %d  (%d epochs each, batch %d, fp32)"
           % (len(args.models) * len(args.seeds), EPOCHS, BATCH))
    aprint("")
    aprint("ESTIMATED TOTAL WALL-CLOCK: %s" % fmt_hms(est))
    aprint("  (from measured per-epoch times in calibrate_time.json,")
    aprint("   plus 10 percent for the per-epoch resume checkpoints)")
    aprint("")
    aprint("split fingerprint: %s  (identical partition in every run)" % fp)
    aprint("train/val/test   : %d / %d / %d"
           % (len(split["train_idx"]), len(split["val_idx"]), len(split["test_idx"])))
    aprint("checkpoints      : %s" % args.run_dir)
    aprint("")

    dump_split_indices(split,
                       os.path.join(args.out_dir, "split_indices.json"),
                       os.path.join(args.out_dir, "split_indices.txt"))

    log_path = os.path.join(args.out_dir, "run_multiseed_log.txt")
    log_f = open(log_path, "a", encoding="ascii", errors="replace", newline="\n")

    def log(s):
        aprint(s)
        log_f.write(s.encode("ascii", "replace").decode("ascii") + "\n")
        log_f.flush()

    log("")
    log("==== session start, estimate %s ====" % fmt_hms(est))

    results_path = os.path.join(args.out_dir, "multiseedlog.json")
    all_runs = []
    if os.path.isfile(results_path):
        try:
            with open(results_path) as f:
                all_runs = json.load(f).get("runs", [])
            log("loaded %d completed runs from a previous session" % len(all_runs))
        except Exception:
            all_runs = []

    def already_done(k, s):
        return any(r.get("model") == k and r.get("seed") == s
                   and r.get("status") == "ok" for r in all_runs)

    t0 = time.time()
    n_total = len(args.models) * len(args.seeds)
    n_done = 0
    for key in args.models:
        for seed in args.seeds:
            n_done += 1
            if already_done(key, seed):
                log("[%d/%d] %s seed=%d : already complete, skipping"
                    % (n_done, n_total, key, seed))
                continue
            log("[%d/%d] %s seed=%d : starting (%s elapsed so far)"
                % (n_done, n_total, key, seed, fmt_hms(time.time() - t0)))
            run_dir = os.path.join(args.run_dir, "%s_seed%d" % (key, seed))
            try:
                r = train_one(key, seed, split, device, run_dir, args.workers, log)
                log("    DONE test acc %.2f%%  macro F1 %.4f  (best val %.2f%% @ep%d)  %s"
                    % (r["test_acc"], r["test_macro_f1"], r["best_val_acc"],
                       r["best_epoch"], fmt_hms(r["runtime_s"])))
            except Exception as e:
                # A failing model must not abort the batch.
                log("    FAILED: %s" % str(e)[:200])
                log(traceback.format_exc()[-800:])
                r = {"status": "error", "model": key, "seed": seed,
                     "error": str(e)}
                torch.cuda.empty_cache()
            all_runs = [x for x in all_runs
                        if not (x.get("model") == key and x.get("seed") == seed)]
            all_runs.append(r)
            ajson(results_path, {"split_fingerprint": fp, "env": env_info(),
                                 "runs": all_runs})

    total_time = time.time() - t0
    log("all runs finished in %s (estimate was %s)"
        % (fmt_hms(total_time), fmt_hms(est)))

    # aggregate
    L = []

    def emit(s=""):
        aprint(s)
        L.append(s)

    emit("=" * 78)
    emit("MULTI-SEED RESULTS - held-out test set (n=%d)" % len(split["test_idx"]))
    emit("=" * 78)
    emit("")
    emit(env_report())
    emit("")
    emit("Seeds: %s. The data split is NOT reseeded: random_state=42 in every")
    emit("run, so all runs share one partition (fingerprint %s)." % fp)
    emit("The seed varies only head init, data order, drop-path, augmentation")
    emit("and MixUp, which isolates training variance from split variance.")
    emit("Model selection: best validation accuracy; that checkpoint is")
    emit("evaluated once on the held-out test set.")
    emit("fp32 throughout, no mixed precision.")
    _compute_s = sum(r.get("runtime_s", 0.0) for r in all_runs
                     if r.get("status") == "ok")
    emit("Total GPU compute across all runs: %s" % fmt_hms(_compute_s))
    emit("  (this session contributed %s; the batch was run across several"
         % fmt_hms(total_time))
    emit("   sessions using the per-epoch resume checkpoints)")
    emit("")
    emit(split_report(split))
    emit("")

    emit("-" * 78)
    emit("PER-MODEL SUMMARY (mean +/- std over %d seeds, with min and max)"
         % len(args.seeds))
    emit("-" * 78)
    hdr = ("%-17s %8s %16s %14s %16s %14s"
           % ("model", "params", "acc mean+/-std", "acc min/max",
              "F1 mean+/-std", "F1 min/max"))
    emit(hdr)
    emit("-" * len(hdr))

    summary = {}
    for key in args.models:
        rs = [r for r in all_runs if r.get("model") == key and r.get("status") == "ok"]
        if not rs:
            emit("%-17s  no successful runs" % key)
            summary[key] = {"n_runs": 0, "status": "failed"}
            continue
        acc = np.array([r["test_acc"] for r in rs])
        f1 = np.array([r["test_macro_f1"] for r in rs])
        pm = rs[0].get("params_m", float("nan"))
        emit("%-17s %7.2fM %8.2f +/- %-5.2f %6.2f / %-6.2f %8.4f +/- %-5.4f %6.4f / %-6.4f"
             % (key, pm, acc.mean(), acc.std(ddof=0), acc.min(), acc.max(),
                f1.mean(), f1.std(ddof=0), f1.min(), f1.max()))
        summary[key] = {
            "n_runs": len(rs), "params_m": pm,
            "acc_mean": float(acc.mean()), "acc_std": float(acc.std(ddof=0)),
            "acc_min": float(acc.min()), "acc_max": float(acc.max()),
            "f1_mean": float(f1.mean()), "f1_std": float(f1.std(ddof=0)),
            "f1_min": float(f1.min()), "f1_max": float(f1.max()),
            "per_seed": {str(r["seed"]): {"acc": r["test_acc"],
                                          "f1": r["test_macro_f1"],
                                          "best_epoch": r["best_epoch"]}
                         for r in rs},
        }
    emit("")

    # per-seed detail
    emit("-" * 78)
    emit("PER-SEED DETAIL")
    emit("-" * 78)
    h2 = "%-17s" + "%12s" * len(args.seeds) + "%14s"
    emit(h2 % tuple(["model"] + ["seed %d" % s for s in args.seeds] + ["published"]))
    emit("-" * (17 + 12 * len(args.seeds) + 14))
    for key in args.models:
        row = ["%-17s" % key]
        for s in args.seeds:
            r = next((x for x in all_runs if x.get("model") == key
                      and x.get("seed") == s and x.get("status") == "ok"), None)
            row.append("%12s" % ("%.2f" % r["test_acc"] if r else "FAIL"))
        ref = REFERENCE_RESULTS.get(key, {}).get("acc")
        row.append("%14s" % ("%.2f" % ref if ref is not None else "-"))
        emit("".join(row))
    emit("")
    emit("The 'published' column is the single-run number in the submitted")
    emit("paper. It is shown for orientation only: it was produced by the")
    emit("original training scripts, so it is not expected to coincide exactly")
    emit("with the seed-42 rerun here.")
    emit("")

    # paper-ready table
    emit("-" * 78)
    emit("PAPER-READY TABLE")
    emit("-" * 78)
    emit("%-17s %12s %22s %22s" % ("Model", "Params (M)",
                                   "Accuracy (%)", "Macro F1"))
    emit("-" * 76)
    for key in args.models:
        s = summary.get(key, {})
        if not s.get("n_runs"):
            emit("%-17s %12s %22s %22s" % (key, "-", "not available", "-"))
            continue
        emit("%-17s %12.3f %22s %22s" % (
            key, s["params_m"],
            "%.2f +/- %.2f" % (s["acc_mean"], s["acc_std"]),
            "%.4f +/- %.4f" % (s["f1_mean"], s["f1_std"])))
    emit("-" * 76)
    emit("Values are mean +/- standard deviation over %d seeds (%s)."
         % (len(args.seeds), ", ".join(str(s) for s in args.seeds)))
    emit("")

    ok_models = [k for k in args.models if summary.get(k, {}).get("n_runs")]
    if ok_models:
        best = max(ok_models, key=lambda k: summary[k]["acc_mean"])
        emit("Highest mean accuracy: %s at %.2f +/- %.2f percent."
             % (best, summary[best]["acc_mean"], summary[best]["acc_std"]))
        ranked = sorted(ok_models, key=lambda k: -summary[k]["acc_mean"])
        if len(ranked) > 1:
            a, b = ranked[0], ranked[1]
            gap = summary[a]["acc_mean"] - summary[b]["acc_mean"]
            pooled = float(np.sqrt(summary[a]["acc_std"] ** 2
                                   + summary[b]["acc_std"] ** 2))
            emit("Gap to the runner-up (%s): %.2f points, against a combined"
                 % (b, gap))
            emit("seed spread of %.2f points. Treat the ranking as decided only" % pooled)
            emit("if the gap clearly exceeds that spread.")
    emit("")

    failed = [r for r in all_runs if r.get("status") != "ok"]
    if failed:
        emit("FAILED RUNS (%d):" % len(failed))
        for r in failed:
            emit("  %-17s seed %-6s %s" % (r.get("model"), r.get("seed"),
                                           str(r.get("error"))[:60]))
        emit("")

    ajson(os.path.join(args.out_dir, "run_multiseed.json"),
          {"env": env_info(), "split_fingerprint": fp,
           "seeds": args.seeds, "epochs": EPOCHS, "batch_size": BATCH,
           "total_wall_clock_s": total_time, "estimate_s": est,
           "summary": summary,
           "runs": [{k: v for k, v in r.items() if k != "history"}
                    for r in all_runs]})
    awrite(os.path.join(args.out_dir, "run_multiseed.txt"), "\n".join(L) + "\n")
    aprint("wrote results/run_multiseed.{txt,json} and multiseedlog.json")
    log_f.close()


if __name__ == "__main__":
    main()
