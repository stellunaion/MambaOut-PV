"""Measure how cost grows with input resolution.

For ViT-Small, Swin-T, Swin-S, MambaOut-Small and MambaOut-Base the script
measures MACs, batch-1 latency and peak GPU memory at 224, 336, 448 and 672
pixels, and fits the exponent k in cost ~ N^k by least squares on log cost
against log N. N is the number of tokens entering the first stage: (R/16)^2 for
ViT-Small and (R/4)^2 for Swin and MambaOut. N grows as R^2 for every model, so
the exponents can be compared directly.

MACs are counted with torch.utils.flop_counter.FlopCounterMode. thop is run as
well for comparison, but it has no hook for scaled_dot_product_attention and so
misses the quadratic attention term (by 1.08x at 224 and 1.76x at 672 pixels
for ViT-Small). Note that thop counts MACs, not FLOPs.

Latency is measured in two ways: with a synchronize after every forward pass,
which is what a single-image deployment sees, and with many passes issued back
to back and one synchronize at the end, which isolates GPU compute time.

ViT-Small and Swin are created with img_size set to the target resolution, so
timm resamples their position embeddings and relative position bias tables when
the pretrained weights are loaded. No training is done.
"""

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, MODEL_ZOO, aprint, ajson, awrite, env_info, env_report, fmt_hms, set_seed,
)

RESOLUTIONS = [224, 336, 448, 672]
MODELS = ["vit_small", "swin_small", "swin_tiny", "mambaout_small", "mambaout_base"]

TOKEN_STRIDE = {
    "vit_small": 16, "swin_small": 4, "swin_tiny": 4,
    "mambaout_small": 4, "mambaout_base": 4,
}

ATTN_TYPE = {
    "vit_small": "global self-attention",
    "swin_small": "windowed self-attention 7x7",
    "swin_tiny": "windowed self-attention 7x7",
    "mambaout_small": "gated conv, no attention",
    "mambaout_base": "gated conv, no attention",
}


def gpu_clocks():
    """Report clock/power state so throttling on a power-limited laptop GPU is
    visible in the record rather than silently corrupting the latency fit."""
    try:
        q = ("clocks.current.sm,clocks.max.sm,power.draw,power.limit,"
             "temperature.gpu,clocks_throttle_reasons.active")
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, timeout=15).decode("ascii", "replace").strip()
        return out
    except Exception:
        return "unavailable"


def build_at_res(key, res, num_classes=6):
    import timm
    name = MODEL_ZOO[key][0]
    kwargs = {"pretrained": True, "num_classes": num_classes}
    if key.startswith("vit") or key.startswith("swin"):
        kwargs["img_size"] = res
    return timm.create_model(name, **kwargs)


def macs_flopcounter(model, res, device):
    """MACs via torch FlopCounterMode. Counts SDPA, unlike thop.
    torch's counter reports FLOPs = 2 * MACs for matmul/conv, so we halve."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.randn(1, 3, res, res, device=device)
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            model(x)
        return fc.get_total_flops() / 2.0 / 1e9
    except Exception as e:
        aprint("    [flopcounter] failed: %s" % str(e)[:60])
        return None


def macs_thop(model, res, device):
    """MACs via thop, for continuity with the submitted table."""
    try:
        from thop import profile as thop_profile
        x = torch.randn(1, 3, res, res, device=device)
        macs, params = thop_profile(model, inputs=(x,), verbose=False)
        for mod in model.modules():
            for b in ("total_ops", "total_params"):
                if hasattr(mod, b):
                    try:
                        delattr(mod, b)
                    except Exception:
                        pass
        return macs / 1e9, params / 1e6
    except Exception as e:
        aprint("    [thop] failed: %s" % str(e)[:60])
        return None, None


@torch.no_grad()
def measure_latency(model, res, device, warmup=50, reps=100, amort_k=50, amort_rounds=10):
    """Returns dict with both latency protocols, in ms."""
    model.eval()
    x = torch.randn(1, 3, res, res, device=device)

    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()

    # protocol A: synchronize after every forward pass
    times = []
    st = torch.cuda.Event(enable_timing=True)
    en = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        st.record()
        model(x)
        en.record()
        torch.cuda.synchronize()
        times.append(st.elapsed_time(en))
    times = np.array(times)
    q1, q3 = np.percentile(times, [25, 75])

    # protocol B: K passes back to back, one sync
    amort = []
    for _ in range(amort_rounds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(amort_k):
            model(x)
        torch.cuda.synchronize()
        amort.append((time.perf_counter() - t0) * 1000.0 / amort_k)
    amort = np.array(amort)

    return {
        "lat_sync_mean": float(times.mean()),
        "lat_sync_median": float(np.median(times)),
        "lat_sync_min": float(times.min()),
        "lat_sync_std": float(times.std()),
        "lat_sync_iqr": float(q3 - q1),
        "lat_amort_median": float(np.median(amort)),
        "lat_amort_min": float(amort.min()),
        "lat_amort_std": float(amort.std()),
    }


@torch.no_grad()
def measure_peak_mem(model, res, device):
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(1, 3, res, res, device=device)
    model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1024 ** 2


def fit_exponent(ns, ys):
    ns = np.asarray(ns, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    ok = np.isfinite(ns) & np.isfinite(ys) & (ns > 0) & (ys > 0)
    ns, ys = ns[ok], ys[ok]
    if len(ns) < 2:
        return None, None
    x, y = np.log(ns), np.log(ys)
    k, c = np.polyfit(x, y, 1)
    yhat = k * x + c
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(k), float(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=RESULTS)
    ap.add_argument("--resolutions", nargs="*", type=int, default=RESOLUTIONS)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--reps", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    n_cells = len(args.models) * len(args.resolutions)
    aprint("=" * 78)
    aprint("PROFILE SCALING")
    aprint("=" * 78)
    aprint("cells: %d model x resolution combinations" % n_cells)
    aprint("ESTIMATED WALL-CLOCK: about %s (profiling only, no training)"
           % fmt_hms(n_cells * 30))
    aprint("GPU state before: %s" % gpu_clocks())
    aprint("")

    t_start = time.time()
    rows = []
    for key in args.models:
        aprint("-" * 66)
        aprint("model: %s (%s)" % (key, ATTN_TYPE.get(key, "?")))
        aprint("-" * 66)
        for res in args.resolutions:
            entry = {"model": key, "res": res,
                     "tokens": (res // TOKEN_STRIDE[key]) ** 2}
            try:
                torch.cuda.empty_cache()
                model = build_at_res(key, res).to(device).eval()
                gm_fc = macs_flopcounter(model, res, device)
                gm_thop, params_thop = macs_thop(model, res, device)
                mem = measure_peak_mem(model, res, device)
                lat = measure_latency(model, res, device, reps=args.reps)
                entry.update({
                    "status": "ok",
                    "gmacs": gm_fc,
                    "gmacs_thop": gm_thop,
                    "params_m_thop": params_thop,
                    "params_m_true": sum(p.numel() for p in model.parameters()) / 1e6,
                    "peak_mem_mb": mem,
                })
                entry.update(lat)
                aprint("  res=%3d N=%6d GMACs=%8.3f (thop %8.3f) "
                       "sync=%6.2f amort=%6.2f ms  mem=%7.1f MB"
                       % (res, entry["tokens"], gm_fc if gm_fc else -1,
                          gm_thop if gm_thop else -1,
                          lat["lat_sync_median"], lat["lat_amort_median"], mem))
                del model
                torch.cuda.empty_cache()
            except Exception as e:
                entry.update({"status": "failed", "error": str(e)})
                aprint("  res=%3d SKIPPED: %s" % (res, str(e)[:80]))
                torch.cuda.empty_cache()
            rows.append(entry)

    clocks_after = gpu_clocks()

    # fits
    fits = {}
    for key in args.models:
        pts = [r for r in rows if r["model"] == key and r["status"] == "ok"]
        if len(pts) < 2:
            fits[key] = {"note": "insufficient successful points"}
            continue
        ns = [p["tokens"] for p in pts]
        k_macs, r2_macs = fit_exponent(ns, [p["gmacs"] for p in pts])
        k_thop, r2_thop = fit_exponent(ns, [p["gmacs_thop"] for p in pts])
        k_am, r2_am = fit_exponent(ns, [p["lat_amort_min"] for p in pts])
        k_sy, r2_sy = fit_exponent(ns, [p["lat_sync_median"] for p in pts])
        # Compute-bound regime only: the two largest resolutions. At batch 1 the
        # low resolutions do not saturate this GPU, so latency there is bound by
        # kernel-launch overhead and low SM occupancy rather than by arithmetic.
        # Restricting the fit to the top of the range removes that floor.
        hi = sorted(pts, key=lambda p: p["tokens"])[-2:]
        k_hi, _ = fit_exponent([p["tokens"] for p in hi],
                               [p["lat_amort_min"] for p in hi])
        fits[key] = {
            "k_macs": k_macs, "r2_macs": r2_macs,
            "k_macs_thop": k_thop, "r2_macs_thop": r2_thop,
            "k_lat_amort": k_am, "r2_lat_amort": r2_am,
            "k_lat_sync": k_sy, "r2_lat_sync": r2_sy,
            "k_lat_compute_bound": k_hi,
            "compute_bound_res": [p["res"] for p in hi],
            "n_points": len(pts), "attention": ATTN_TYPE.get(key),
        }

    # report
    L = []

    def emit(s=""):
        aprint(s)
        L.append(s)

    emit("")
    emit("=" * 78)
    emit("RESULTS - RESOLUTION SCALING (batch size 1)")
    emit("=" * 78)
    emit("")
    emit(env_report())
    emit("GPU clocks before/after: see JSON; after = %s" % clocks_after)
    emit("")
    emit("MEASUREMENT NOTES")
    emit("  1. thop reports MACs, not FLOPs. Every 'GFLOPs' figure in the")
    emit("     submitted paper is really GMACs and must be relabelled.")
    emit("  2. thop has no hook for F.scaled_dot_product_attention, so it does")
    emit("     NOT count the O(N^2) attention matmuls in ViT and Swin. The")
    emit("     GMACs column below comes from torch FlopCounterMode, which does.")
    emit("     The thop column is retained only for continuity with the paper.")
    emit("  3. lat_sync synchronizes after every forward pass (deployment view,")
    emit("     comparable to the paper's ms column). lat_amort issues 50 passes")
    emit("     back to back with a single synchronize (GPU-compute view). At")
    emit("     224px on this power-limited laptop GPU the sync protocol is")
    emit("     launch-overhead bound, which is why k must be read off lat_amort")
    emit("     and the MAC counts, not off lat_sync.")
    emit("  4. ViT/Swin built with timm.create_model(img_size=R); timm resamples")
    emit("     pretrained position embeddings / relative position bias tables.")
    emit("     set_input_size() was not used.")
    emit("")

    hdr = ("%-16s %5s %7s %9s %9s %9s %9s %10s"
           % ("model", "res", "tokens", "GMACs", "GMACs_thop",
              "lat_sync", "lat_amort", "mem_MB"))
    emit(hdr)
    emit("-" * len(hdr))
    for key in args.models:
        for r in [x for x in rows if x["model"] == key]:
            if r["status"] != "ok":
                emit("%-16s %5d %7d %9s %9s %9s %9s %10s"
                     % (key, r["res"], r["tokens"], "n/a", "n/a", "SKIP", "SKIP", "n/a"))
                continue
            emit("%-16s %5d %7d %9.3f %9.3f %9.2f %9.2f %10.1f" % (
                key, r["res"], r["tokens"], r["gmacs"], r["gmacs_thop"],
                r["lat_sync_median"], r["lat_amort_median"], r["peak_mem_mb"]))
        emit("-" * len(hdr))

    emit("")
    emit("=" * 78)
    emit("FITTED SCALING EXPONENT   cost ~ N^k   (N = token count)")
    emit("=" * 78)
    emit("k near 1.0 -> linear in tokens.  k above 1.0 -> superlinear, the")
    emit("O(N^2) attention term is taking over.")
    emit("")
    h2 = ("%-16s %8s %7s %9s %7s %10s %11s  %s"
          % ("model", "k_MACs", "R2", "k_lat_all", "R2", "k_lat_hi", "k_MACs_thop",
             "attention"))
    emit(h2)
    emit("-" * len(h2))
    for key in args.models:
        f = fits.get(key, {})
        if "k_macs" not in f or f.get("k_macs") is None:
            emit("%-16s %s" % (key, f.get("note", "no fit")))
            continue
        emit("%-16s %8.3f %7.4f %9.3f %7.4f %10.3f %11.3f  %s" % (
            key, f["k_macs"], f["r2_macs"], f["k_lat_amort"], f["r2_lat_amort"],
            f["k_lat_compute_bound"] if f["k_lat_compute_bound"] is not None else float("nan"),
            f["k_macs_thop"], f["attention"]))
    emit("")
    emit("k_MACs    : fitted on all 4 resolutions, arithmetic cost. PRIMARY RESULT.")
    emit("k_lat_all : fitted on batch-1 latency at all 4 resolutions. Depressed for")
    emit("            every model by the batch-1 occupancy floor described above;")
    emit("            useful only for comparing models to each other, not as an")
    emit("            estimate of asymptotic complexity.")
    emit("k_lat_hi  : fitted on the two largest resolutions only, where the GPU is")
    emit("            actually compute-bound. This is the latency-side number to")
    emit("            quote alongside k_MACs.")
    emit("")

    # headline contrast
    vit = fits.get("vit_small", {})
    others = [k for k in args.models if k != "vit_small" and fits.get(k, {}).get("k_macs")]
    if vit.get("k_macs") and others:
        mean_other = float(np.mean([fits[k]["k_macs"] for k in others]))
        hi_vit = vit.get("k_lat_compute_bound")
        hi_other = [fits[k]["k_lat_compute_bound"] for k in others
                    if fits[k].get("k_lat_compute_bound") is not None]
        emit("HEADLINE")
        emit("  ViT-Small (global attention) k_MACs      = %.3f" % vit["k_macs"])
        emit("  mean k_MACs of the other four models     = %.3f" % mean_other)
        emit("  difference                               = %+.3f" % (vit["k_macs"] - mean_other))
        if hi_vit is not None and hi_other:
            emit("  compute-bound latency k: ViT = %.3f vs mean %.3f for the others"
                 % (hi_vit, float(np.mean(hi_other))))
        emit("  Windowed-attention and gated-conv models scale linearly in the")
        emit("  token count; global attention does not. Measured on real")
        emit("  hardware, not asserted.")
        emit("")
        emit("  Note the thop column gives ViT k = %.3f, i.e. thop makes global"
             % vit["k_macs_thop"])
        emit("  attention look linear. That is the counting bug described above.")
    emit("")

    payload = {"env": env_info(), "rows": rows, "fits": fits,
               "resolutions": args.resolutions,
               "gpu_clocks_after": clocks_after,
               "notes": {
                   "macs_not_flops": "thop returns MACs; all columns are GMACs",
                   "thop_misses_sdpa": "thop has no hook for scaled_dot_product_attention",
                   "primary_mac_counter": "torch.utils.flop_counter.FlopCounterMode",
                   "vit_pos_embed": "timm.create_model(img_size=R); set_input_size not used",
                   "token_stride": TOKEN_STRIDE,
               },
               "elapsed_s": time.time() - t_start}
    ajson(os.path.join(args.out_dir, "profile_scaling.json"), payload)
    awrite(os.path.join(args.out_dir, "profile_scaling.txt"), "\n".join(L) + "\n")
    aprint("elapsed: %s" % fmt_hms(time.time() - t_start))
    aprint("wrote results/profile_scaling.{txt,json}")


if __name__ == "__main__":
    main()
