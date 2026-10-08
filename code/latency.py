"""Measure batch-1 latency for every model and resolution in one session.

Earlier latency figures for the same model came from different sessions and
protocols and differed by up to 57 percent, because batch-1 latency on a
power-limited laptop GPU drifts from session to session. This script measures
every value the paper reports in a single session with a single protocol.

Each value is the median of 100 timed iterations after 50 warm-up iterations,
timed with CUDA events and a synchronize after every iteration. The whole sweep
is repeated several times in interleaved order, and the median across repeats
is reported with the minimum and maximum, so the spread is visible. GPU clock
and power are logged at every repeat.

VMamba-T needs the `vmamba` environment for its fused CUDA kernel. Run the
script there with --models vmamba_tiny and its results are merged into the
same file.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, MODEL_ZOO, aprint, ajson, awrite, build_model, env_info, env_report,
    fmt_hms, register_builder, set_seed,
)

TABLE6_MODELS = ["vgg16", "resnet50", "efficientnet_b0", "vit_small",
                 "swin_small", "swin_tiny", "convnext_tiny", "maxvit_tiny",
                 "mobilenetv3_l", "efficientnetv2_s", "mambaout_small",
                 "mambaout_base", "vmamba_tiny"]
SCALING_MODELS = ["vit_small", "swin_small", "swin_tiny",
                  "mambaout_small", "mambaout_base"]
SCALING_RES = [224, 336, 448, 672]

WARMUP = 50
TIMED = 100
REPEATS = 3

DISPLAY = {
    "vgg16": "VGG16", "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0",
    "vit_small": "ViT-Small", "swin_small": "Swin-S", "swin_tiny": "Swin-T",
    "convnext_tiny": "ConvNeXt-T", "maxvit_tiny": "MaxViT-T",
    "mobilenetv3_l": "MobileNetV3-L", "efficientnetv2_s": "EfficientNetV2-S",
    "mambaout_small": "MambaOut-Small", "mambaout_base": "MambaOut-Base",
    "vmamba_tiny": "VMamba-T",
}


def gpu_state():
    try:
        q = "clocks.current.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active"
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=15).decode("ascii", "replace").strip()
        return out
    except Exception:
        return "unavailable"


def build_at(key, res):
    import timm
    if key in ("vmamba_tiny",):
        return build_model(key, num_classes=6, pretrained=True)
    name = MODEL_ZOO[key][0]
    kw = {"pretrained": False, "num_classes": 6}
    if (key.startswith("vit") or key.startswith("swin")) and res != 224:
        kw["img_size"] = res
    return timm.create_model(name, **kw)


@torch.no_grad()
def timed_latency(model, res, device):
    """Manuscript protocol: 50 warm-up, 100 timed, sync each iteration."""
    model.eval()
    x = torch.randn(1, 3, res, res, device=device)
    for _ in range(WARMUP):
        model(x)
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(TIMED):
        st.record()
        model(x)
        en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en))
    ts = np.array(ts)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model(x)
    torch.cuda.synchronize()
    mem = torch.cuda.max_memory_allocated() / 1024 ** 2
    return float(np.median(ts)), float(ts.std()), mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    device = "cuda"

    try:
        from baselines import build_vmamba_tiny
        register_builder("vmamba_tiny", build_vmamba_tiny)
    except Exception:
        pass

    def kernel_ok():
        try:
            import torch  # noqa
            import selective_scan_cuda_oflex  # noqa
            return True
        except Exception:
            return False

    # cells = (model, res)
    cells = []
    want = args.models or TABLE6_MODELS
    for m in want:
        if m == "vmamba_tiny" and not kernel_ok():
            continue
        cells.append((m, 224))
    for m in SCALING_MODELS:
        if args.models and m not in args.models:
            continue
        for r in SCALING_RES:
            if r != 224:
                cells.append((m, r))

    aprint("=" * 84)
    aprint("AUTHORITATIVE LATENCY MEASUREMENT - single session, one protocol")
    aprint("=" * 84)
    aprint("protocol : batch 1, %d warm-up, %d timed, sync per iteration, median"
           % (WARMUP, TIMED))
    aprint("cells    : %d   repeats: %d" % (len(cells), args.repeats))
    aprint("ESTIMATED WALL-CLOCK: about %s" % fmt_hms(len(cells) * args.repeats * 4))
    aprint("GPU at start: %s" % gpu_state())
    aprint("")

    t0 = time.time()
    obs = {}
    clocks = []
    for rep in range(args.repeats):
        aprint("--- repeat %d/%d --- %s" % (rep + 1, args.repeats, gpu_state()))
        clocks.append(gpu_state())
        for key, res in cells:
            try:
                model = build_at(key, res).to(device).eval()
                lat, sd, mem = timed_latency(model, res, device)
                obs.setdefault((key, res), []).append({"lat": lat, "sd": sd, "mem": mem})
                del model
                torch.cuda.empty_cache()
            except Exception as e:
                aprint("    %-16s %4d FAILED: %s" % (key, res, str(e)[:70]))
                obs.setdefault((key, res), [])
        done = sum(len(v) for v in obs.values())
        aprint("    %d measurements so far (%s elapsed)" % (done, fmt_hms(time.time() - t0)))

    # report
    L = []

    def emit(s=""):
        aprint(s)
        L.append(s)

    emit("=" * 96)
    emit("AUTHORITATIVE LATENCY - use these figures in every table")
    emit("=" * 96)
    emit("")
    emit(env_report())
    emit("")
    emit("Protocol: batch size 1; %d warm-up then %d timed iterations;" % (WARMUP, TIMED))
    emit("per-iteration CUDA-event timing with a synchronize after each; median.")
    emit("The whole sweep was repeated %d times in one session. The spread column"
         % args.repeats)
    emit("is the across-repeat min-max range and is the honest precision of this")
    emit("measurement on a power-capped laptop GPU.")
    emit("")
    emit("GPU state at each repeat:")
    for i, c in enumerate(clocks, 1):
        emit("  repeat %d: %s" % (i, c))
    emit("")

    h = "%-18s %6s %11s %11s %11s %9s" % ("Model", "Res", "Latency ms",
                                          "spread", "rel spread", "Peak MB")
    emit(h)
    emit("-" * len(h))
    final = {}
    for key, res in cells:
        v = obs.get((key, res), [])
        if not v:
            emit("%-18s %6d %11s %11s %11s %9s"
                 % (DISPLAY.get(key, key), res, "FAILED", "-", "-", "-"))
            continue
        lats = np.array([x["lat"] for x in v])
        mems = np.array([x["mem"] for x in v])
        med = float(np.median(lats))
        rng = float(lats.max() - lats.min())
        rel = 100.0 * rng / med if med else float("nan")
        final["%s@%d" % (key, res)] = {
            "latency_ms": med, "spread_ms": rng, "rel_spread_pct": rel,
            "peak_mem_mb": float(np.median(mems)),
            "observations": [round(float(x), 3) for x in lats]}
        emit("%-18s %6d %11.2f %11.2f %10.1f%% %9.1f"
             % (DISPLAY.get(key, key), res, med, rng, rel, float(np.median(mems))))
    emit("-" * len(h))
    emit("")

    rels = [v["rel_spread_pct"] for v in final.values() if np.isfinite(v["rel_spread_pct"])]
    if rels:
        emit("Across-repeat relative spread: median %.1f%%, worst %.1f%%"
             % (float(np.median(rels)), float(max(rels))))
        emit("")
        emit("PRECISION STATEMENT FOR THE MANUSCRIPT")
        emit("  Batch-1 latency on this hardware repeats to within about %.0f%%"
             % float(np.median(rels)))
        emit("  across measurement sessions. Latency figures should therefore be")
        emit("  quoted to the nearest 0.1 ms at most, and small differences")
        emit("  between models should not be interpreted. The GMACs column is")
        emit("  deterministic and carries no such caveat.")
    emit("")
    emit("elapsed: %s" % fmt_hms(time.time() - t0))

    # Merge with cells already on disk. A partial run, for example
    # --models vmamba_tiny in its own conda environment, would otherwise
    # overwrite the full sweep. Cells measured in this run take precedence.
    out_json = os.path.join(args.out_dir, "latency_final.json")
    merged, prior_meta = dict(final), {}
    if os.path.isfile(out_json):
        try:
            with open(out_json) as f:
                prior = json.load(f)
            for k, v in prior.get("cells", {}).items():
                merged.setdefault(k, v)
            prior_meta = prior.get("gpu_state_by_session", {})
            aprint("merged with %d pre-existing cells on disk"
                   % len(prior.get("cells", {})))
        except Exception as e:
            aprint("WARN: could not merge prior results (%s); writing fresh"
                   % str(e)[:60])
    prior_meta[time.strftime("%Y-%m-%d %H:%M:%S")] = {
        "models": sorted({k.rsplit("@", 1)[0] for k in final}),
        "gpu_state_per_repeat": clocks}
    ajson(out_json,
          {"env": env_info(), "protocol": {"batch": 1, "warmup": WARMUP,
                                           "timed": TIMED, "repeats": args.repeats},
           "gpu_state_per_repeat": clocks,
           "gpu_state_by_session": prior_meta, "cells": merged})
    awrite(os.path.join(args.out_dir, "latency_final.txt"), "\n".join(L) + "\n")
    aprint("wrote results/latency_final.{txt,json}")


if __name__ == "__main__":
    main()
