"""Training runs of the paper: the shared recipe, the factorial and the ablation.

Every run goes through multiseed.train_one(), so optimisation, augmentation,
checkpoint selection and evaluation are the same as in the earlier runs except
for the settings below.

Recipe U, shared by all models: lr 2e-4, weight decay 0.05, no head-only
warm-up, no MixUp and no label smoothing. Recipe T, the earlier MambaOut-Base
recipe: lr 1e-4, weight decay 0.01, a 10-epoch head-only warm-up at
lr 1e-3, MixUp with alpha 0.3 on every batch and label smoothing 0.1.

Job families:
  holdout  model x recipe x seed on the fixed 608/130/131 split (fingerprint
           2b435cfea84a8a62): MambaOut-Base under recipe U and the backbone x
           recipe factorial
  abl      the ablation rows of ablation.py at seeds 123 and 2024 (seed 42
           already exists)
  cv       five-fold cross-validation with an inner validation split; defined
           but not run for the paper
  mitig    training with swapped backgrounds; defined but not run

Each finished job is written to <out>/jobs/<id>.json with its per-image test
logits, so any paired test can be computed later. Workers claim jobs with lock
files, a lock left by a dead process is taken over, and a resume checkpoint is
written every epoch, so several workers can share one queue. Optional files
ALLOWED and DEADLINE in the run directory limit which jobs a worker starts and
until when.
"""

import argparse
import hashlib
import json
import os
import socket
import sys
import time
import traceback

import random

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    PVDataset, aprint, ajson, build_model, env_info, eval_transform,
    fmt_hms, load_checkpoint_into, make_split, register_builder,
    split_fingerprint, MASKS, RESULTS,
)
import multiseed as rm  # noqa: E402
import ablation as ra  # noqa: E402

EXPECTED_FP = "2b435cfea84a8a62"
SEEDS = [42, 123, 2024]
CV_FOLDS = 5
CV_EPOCHS = 30
CV_SEED = 42
CV_INNER_VAL = 0.15

RECIPES = {
    "U": {"lr": 2e-4, "wd": 0.05, "two_stage": False, "head_lr": None,
          "head_epochs": 0, "mixup_alpha": 0.0, "label_smoothing": 0.0},
    "T": dict(ra.FULL_MAMBAOUT_CFG),
}

TIMM_MODELS = ["mambaout_base", "convnext_tiny", "maxvit_tiny", "mambaout_small",
               "vgg16", "resnet50", "swin_small", "swin_tiny", "vit_small",
               "efficientnet_b0", "mobilenetv3_l", "efficientnetv2_s"]
ALL_MODELS = TIMM_MODELS + ["vmamba_tiny"]


# job list, in priority order
def build_jobs():
    J = []

    def hold(model, recipe, seeds, prio):
        for s in seeds:
            J.append({"id": "holdout__%s__%s__s%d" % (model, recipe, s),
                      "family": "holdout", "model": model, "recipe": recipe,
                      "seed": s, "prio": prio})

    # MambaOut-Base under recipe U, so that all models share one recipe
    hold("mambaout_base", "U", SEEDS, 1)
    # its closest competitors under recipe T, for the factorial
    hold("convnext_tiny", "T", SEEDS, 2)
    hold("maxvit_tiny", "T", SEEDS, 2)
    # VGG16 and ResNet-50 under recipe T (seed 42 comes from ablation.py)
    hold("vgg16", "T", [123, 2024], 3)
    hold("resnet50", "T", [123, 2024], 3)
    # five-fold cross-validation of every model under recipe U (defined, not run)
    for m in ALL_MODELS:
        for k in range(CV_FOLDS):
            J.append({"id": "cv__%s__U__f%d" % (m, k), "family": "cv",
                      "model": m, "recipe": "U", "seed": CV_SEED, "fold": k,
                      "prio": 5})
    # ablation rows of MambaOut-Base at seeds 123 and 2024, queued before
    # the cross-validation
    keep = ("r1_", "r2_", "r3_", "r4_", "r5_", "r8_")
    for rid, model, label, cfg in ra.rows():
        if not rid.startswith(keep):
            continue
        for s in (123, 2024):
            J.append({"id": "abl__%s__s%d" % (rid, s), "family": "abl",
                      "model": model, "row": rid, "label": label,
                      "cfg": cfg, "seed": s, "prio": 4})
    # background-swap training of MambaOut-Base under recipe U (defined, not run)
    for s in SEEDS:
        J.append({"id": "mitig__mambaout_base__U_bgswap__s%d" % s, "family": "mitig",
                  "model": "mambaout_base", "recipe": "U", "seed": s, "prio": 4})
    # remaining backbones under recipe T
    hold("mambaout_small", "T", SEEDS, 6)
    hold("swin_small", "T", SEEDS, 6)
    hold("vmamba_tiny", "T", SEEDS, 6)
    for m in ["swin_tiny", "vit_small", "efficientnet_b0", "mobilenetv3_l",
              "efficientnetv2_s"]:
        hold(m, "T", SEEDS, 7)
    return J


# splits
def cv_folds(split):
    """Stratified 5-fold assignment over all 869 images, plus an inner
    stratified validation split inside each training fold."""
    y = split["y"]
    idx = np.arange(len(y))
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED)
    folds = []
    for k, (tr, te) in enumerate(skf.split(idx, y)):
        tr2, va = train_test_split(tr, test_size=CV_INNER_VAL, stratify=y[tr],
                                   random_state=CV_SEED)
        folds.append({"train_idx": np.sort(tr2), "val_idx": np.sort(va),
                      "test_idx": np.sort(te)})
    return folds


def cv_fingerprint(split, folds):
    h = hashlib.sha256()
    root = split["root"]
    for k, f in enumerate(folds):
        for name in ("train_idx", "val_idx", "test_idx"):
            h.update(("%d:%s" % (k, name)).encode("ascii"))
            for i in f[name]:
                rel = os.path.relpath(split["samples"][int(i)][0], root)
                h.update(rel.replace("\\", "/").encode("ascii", "replace"))
    return h.hexdigest()[:16]


def job_split(job, split, folds):
    if job["family"] != "cv":
        return split
    f = folds[job["fold"]]
    s = dict(split)
    s["train_idx"], s["val_idx"], s["test_idx"] = f["train_idx"], f["val_idx"], f["test_idx"]
    return s


MASK_DIR = MASKS
BGSWAP_P = 0.5


def mask_file(split, i):
    rel = os.path.relpath(split["samples"][int(i)][0], split["root"]).replace("\\", "/")
    return os.path.join(MASK_DIR, os.path.splitext(rel.replace("/", "__"))[0] + ".png")


def masks_ready(split):
    have = sum(os.path.isfile(mask_file(split, i)) for i in split["train_idx"])
    return have >= 0.95 * len(split["train_idx"])


def make_bgswap_dataset(split, p=BGSWAP_P, side=256):
    """Counterfactual background augmentation. With probability p the
    background of a training image (outside its verified panel mask) is
    replaced by the background of a random training image of a different
    class, whose own panel region is blurred first so that it carries no
    class evidence. Breaks the class-background correlation while leaving
    the panel, and the label, unchanged. Applied before the usual train
    transform, whose first step is the same 256 x 256 resize."""
    train_set = set(int(i) for i in split["train_idx"])
    y = split["y"]
    donors = {c: [j for j in train_set if int(y[j]) != c] for c in range(len(split["classes"]))}

    def load_mask(i):
        f = mask_file(split, i)
        if not os.path.isfile(f):
            return None
        return np.array(Image.open(f).resize((side, side), Image.NEAREST)) > 127

    class BGSwapDataset(PVDataset):
        def __init__(self, samples, indices, transform):
            super().__init__(samples, indices, transform)
            self.swap = set(int(i) for i in np.asarray(indices)) == train_set

        def __getitem__(self, k):
            i = int(self.indices[k])
            path, label = self.samples[i]
            img = Image.open(path).convert("RGB")
            if self.swap and random.random() < p:
                mi = load_mask(i)
                if mi is not None and 0.05 < mi.mean() < 0.95:
                    j = random.choice(donors[int(label)])
                    dimg = Image.open(self.samples[j][0]).convert("RGB").resize((side, side))
                    d = np.array(dimg)
                    mj = load_mask(j)
                    if mj is not None:
                        blur = np.array(dimg.filter(ImageFilter.GaussianBlur(15)))
                        d[mj] = blur[mj]
                    a = np.array(img.resize((side, side)))
                    a[~mi] = d[~mi]
                    img = Image.fromarray(a)
            return self.transform(img), label

    return BGSwapDataset


def job_cfg(job):
    if job["family"] == "abl":
        return dict(job["cfg"])
    return dict(RECIPES[job["recipe"]])


# locking
def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def try_claim(lock_dir, jid):
    path = os.path.join(lock_dir, jid + ".lock")
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, ("%d %s\n" % (os.getpid(), socket.gethostname())).encode("ascii"))
            os.close(fd)
            return path
        except FileExistsError:
            try:
                pid = int(open(path).read().split()[0])
            except Exception:
                pid = -1
            if pid > 0 and pid_alive(pid):
                return None
            try:
                os.remove(path)          # stale lock from a dead worker
            except OSError:
                return None
    return None


# inference for per-image logits
@torch.no_grad()
def test_logits(model_key, best_path, split, device):
    # the VMamba builder refuses pretrained=False; its ImageNet weights are
    # overwritten by the checkpoint immediately below
    model = build_model(model_key, num_classes=6, pretrained=(model_key == "vmamba_tiny"))
    missing, unexpected = load_checkpoint_into(model, best_path, device="cpu")
    model.to(device).eval()
    ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    out, gts = [], []
    for x, y in dl:
        out.append(model(x.to(device)).float().cpu().numpy())
        gts.append(y.numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(out), np.concatenate(gts), len(missing), len(unexpected)


def enable_grad_ckpt(m, segments=4):
    """Turn on activation checkpointing. timm models that implement it are
    switched on directly; models whose implementation refuses (timm VGG asserts)
    get their `features` Sequential checkpointed in segments by patching that
    module's forward on the instance, so parameter names and saved checkpoints
    are unchanged."""
    from torch.utils.checkpoint import checkpoint_sequential
    try:
        m.set_grad_checkpointing(True)
        return "timm"
    except (AttributeError, AssertionError, NotImplementedError):
        pass
    seq = getattr(m, "features", None)
    if not isinstance(seq, torch.nn.Sequential):
        return None
    plain = seq.forward

    def fwd(x, _seq=seq, _plain=plain):
        if _seq.training and torch.is_grad_enabled():
            return checkpoint_sequential(_seq, segments, x, use_reentrant=False)
        return _plain(x)
    seq.forward = fwd
    return "features"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--run-dir", default=os.path.expanduser("~/pv_runs_rev"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-prio", type=int, default=99)
    ap.add_argument("--only", nargs="*", default=None, help="job id substrings")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--name", default="w%d" % os.getpid())
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="activation (gradient) checkpointing: recomputes block "
                         "activations in the backward pass instead of storing "
                         "them; lowers GPU memory, leaves the computation unchanged")
    args = ap.parse_args()

    if args.grad_ckpt:
        _orig_build = rm.build_model

        def _build_ckpt(*a, **kw):
            m = _orig_build(*a, **kw)
            enable_grad_ckpt(m)
            return m
        rm.build_model = _build_ckpt

    jobs_dir = os.path.join(args.out_dir, "jobs")
    logs_dir = os.path.join(args.out_dir, "logs")
    lock_dir = os.path.join(args.run_dir, "locks")
    for d in (jobs_dir, logs_dir, lock_dir):
        os.makedirs(d, exist_ok=True)

    # which jobs this interpreter may take
    vm_ok = False
    try:
        import baselines as reb
        if reb.kernel_available():
            register_builder("vmamba_tiny", reb.build_vmamba_tiny)
            vm_ok = True
    except Exception:
        vm_ok = False

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    if fp != EXPECTED_FP:
        aprint("*** split fingerprint %s != %s, refusing to run ***" % (fp, EXPECTED_FP))
        sys.exit(2)
    folds = cv_folds(split)
    cvfp = cv_fingerprint(split, folds)

    jobs = [j for j in build_jobs() if j["prio"] <= args.max_prio]
    if args.only:
        jobs = [j for j in jobs if any(s in j["id"] for s in args.only)]
    jobs = [j for j in jobs if (j["model"] == "vmamba_tiny") == vm_ok]

    def done(j):
        return os.path.isfile(os.path.join(jobs_dir, j["id"] + ".json"))

    if args.list:
        for j in jobs:
            aprint("%-58s prio %d  %s" % (j["id"], j["prio"], "DONE" if done(j) else ""))
        aprint("%d jobs, %d done; split %s, cv %s, vmamba-capable %s"
               % (len(jobs), sum(done(j) for j in jobs), fp, cvfp, vm_ok))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wlog = open(os.path.join(logs_dir, "worker_%s.log" % args.name), "a",
                encoding="ascii", errors="replace", newline="\n")

    def log(s):
        line = "[%s %s] %s" % (time.strftime("%m-%d %H:%M:%S"), args.name, s)
        aprint(line)
        wlog.write(line + "\n")
        wlog.flush()

    log("worker start: %d candidate jobs, split %s, cv %s, vmamba %s, grad-ckpt %s"
        % (len(jobs), fp, cvfp, vm_ok, args.grad_ckpt))
    t0 = time.time()
    n_run = 0
    # optional restriction and ordering: <run-dir>/ALLOWED lists job ids in
    # priority order; <run-dir>/DEADLINE holds a unix time after which no job
    # may still be running (a job is only started if its estimated duration fits)
    allowed_p = os.path.join(args.run_dir, "ALLOWED")
    if os.path.isfile(allowed_p):
        order = [l.strip() for l in open(allowed_p) if l.strip()]
        rank = {jid: k for k, jid in enumerate(order)}
        jobs = sorted([j for j in jobs if j["id"] in rank], key=lambda q: rank[q["id"]])
        for k, j in enumerate(jobs):
            j["prio"] = k
    est_min = {"mambaout_base": 55, "vgg16": 48, "resnet50": 18, "convnext_tiny": 30, "maxvit_tiny": 40,
               "mambaout_small": 40, "swin_small": 30}
    for j in sorted(jobs, key=lambda q: q["prio"]):
        dl_p = os.path.join(args.run_dir, "DEADLINE")
        if os.path.isfile(dl_p):
            deadline = float(open(dl_p).read().strip())
            need = 60 * est_min.get(j["model"], 45) * (0.3 if j["family"] == "cv" else 1.0)
            if time.time() + need > deadline:
                if not done(j):
                    log("deadline: not starting %s (needs ~%d min)" % (j["id"], need / 60))
                continue
        # graceful stop between jobs: touch <run-dir>/STOP_<name> or STOP_ALL
        if any(os.path.exists(os.path.join(args.run_dir, f))
               for f in ("STOP_ALL", "STOP_" + args.name)):
            log("stop file found, exiting between jobs")
            break
        if done(j):
            continue
        if j["family"] == "mitig" and not masks_ready(split):
            continue
        lock = try_claim(lock_dir, j["id"])
        if lock is None:
            continue
        if done(j):                       # finished while we were claiming
            os.remove(lock)
            continue
        n_run += 1
        run_dir = os.path.join(args.run_dir, j["family"], j["id"])
        s = job_split(j, split, folds)
        cfg = job_cfg(j)
        rm.EPOCHS = CV_EPOCHS if j["family"] == "cv" else 100
        log("START %s  (lr %.0e wd %.2f two_stage %s mixup %.1f ls %.1f pre %s, "
            "%d epochs, train/val/test %d/%d/%d)"
            % (j["id"], cfg["lr"], cfg["wd"], cfg["two_stage"], cfg["mixup_alpha"],
               cfg["label_smoothing"], cfg.get("pretrained", True), rm.EPOCHS,
               len(s["train_idx"]), len(s["val_idx"]), len(s["test_idx"])))
        jl = open(os.path.join(logs_dir, j["id"] + ".log"), "a", encoding="ascii",
                  errors="replace", newline="\n")

        def jlog(msg):
            jl.write(msg + "\n")
            jl.flush()

        _orig_ds = rm.PVDataset
        if j["family"] == "mitig":
            rm.PVDataset = make_bgswap_dataset(split)
            cfg["bgswap_p"] = BGSWAP_P
        try:
            r = rm.train_one(j["model"], j["seed"], s, device, run_dir,
                             args.workers, jlog, cfg=cfg)
            rm.PVDataset = _orig_ds
            best = os.path.join(run_dir, "best.pth")
            logits, gts, nmiss, nunex = test_logits(j["model"], best, s, device)
            preds = logits.argmax(1)
            acc_re = float((preds == gts).mean() * 100.0)
            rec = {k: v for k, v in r.items() if k != "history"}
            rec.update({
                "job": {k: v for k, v in j.items() if k != "cfg"},
                "cfg": cfg, "epochs": rm.EPOCHS,
                "split_fingerprint": fp,
                "cv_fingerprint": cvfp if j["family"] == "cv" else None,
                "test_idx": [int(i) for i in s["test_idx"]],
                "test_files": [os.path.relpath(split["samples"][int(i)][0], split["root"])
                               for i in s["test_idx"]],
                "test_labels": gts.tolist(),
                "test_logits": np.round(logits, 5).tolist(),
                "acc_recomputed": acc_re,
                "acc_match": abs(acc_re - r["test_acc"]) < 1e-6,
                "load_missing": nmiss, "load_unexpected": nunex,
                "history": r.get("history", []),
                "env": env_info(), "worker": args.name,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            tmp = os.path.join(jobs_dir, j["id"] + ".json.tmp")
            ajson(tmp, rec)
            os.replace(tmp, os.path.join(jobs_dir, j["id"] + ".json"))
            log("DONE  %s  test acc %.2f%%  F1 %.4f  best ep %d  %s  (recheck %s)"
                % (j["id"], r["test_acc"], r["test_macro_f1"], r["best_epoch"],
                   fmt_hms(r["runtime_s"]), "OK" if rec["acc_match"] else "MISMATCH"))
        except Exception as e:
            log("FAIL  %s : %s" % (j["id"], str(e)[:200]))
            jlog(traceback.format_exc())
            torch.cuda.empty_cache()
        finally:
            rm.PVDataset = _orig_ds
            jl.close()
            try:
                os.remove(lock)
            except OSError:
                pass
    log("worker exit: ran %d jobs in %s" % (n_run, fmt_hms(time.time() - t0)))
    wlog.close()


if __name__ == "__main__":
    main()
