"""All statistical tables of the paper.

The inputs are per-image, so every comparison is paired on the same images:
results/predictions.json (checkpoints evaluated by predict.py) and
results/jobs/*.json (runs from train.py).

A. Hold-out results for all 13 models under recipe U, three seeds each: mean and
   standard deviation, macro F1 and a Wilson interval on the seed-pooled accuracy.
B. Paired tests of MambaOut-Base against every other model: an exact McNemar
   test per seed; a seed-pooled test in which each image contributes its mean
   correctness over the three seeds, with a two-sided sign-flip permutation
   test and a bootstrap confidence interval over images; and a GEE logistic
   model clustered by image. Holm correction is applied across the 12 contrasts.
C. Backbone x recipe factorial: two-way ANOVA on run accuracy, and the recipe
   effect of each backbone tested at the image level.
D. Ablation of MambaOut-Base: each row against the full recipe, three seeds per
   row, with Welch's t-test and the image-level permutation test.
E. Per-class metrics averaged over seeds and the confusion matrix summed over
   seeds, for recipe U, recipe T and Checkpoint A.
F. Five-fold cross-validation, computed only when those runs exist; the
   paper does not use it.
G. Minimum detectable difference (80 percent power, alpha 0.05) for a paired
   comparison at the median discordance between MambaOut-Base and the other
   models, for 131 and 869 images.

Output: results/stats.json and results/stats.txt
"""

import glob
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, ajson, aprint, awrite  # noqa: E402

RES = RESULTS
SEEDS = [42, 123, 2024]
CLASSES = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"]
NICE = {"mambaout_base": "MambaOut-Base", "mambaout_small": "MambaOut-Small",
        "maxvit_tiny": "MaxViT-T", "convnext_tiny": "ConvNeXt-T",
        "vmamba_tiny": "VMamba-T", "resnet50": "ResNet-50", "vgg16": "VGG16",
        "swin_tiny": "Swin-T", "vit_small": "ViT-Small", "swin_small": "Swin-S",
        "efficientnet_b0": "EfficientNet-B0", "mobilenetv3_l": "MobileNetV3-L",
        "efficientnetv2_s": "EfficientNetV2-S"}
MODELS = list(NICE.keys())
RNG = np.random.default_rng(20261006)


# loading
def load_runs():
    """Return dict run_key -> {'logits': (n,6), 'labels': (n,), 'idx': list}"""
    R = {}
    pe = json.load(open(os.path.join(RES, "predictions.json")))
    labels = np.array(pe["test_labels"])
    for k, v in pe["runs"].items():
        R[k] = {"logits": np.array(v["logits"]), "labels": labels,
                "files": pe["test_files"]}
    for f in sorted(glob.glob(os.path.join(RES, "jobs", "*.json"))):
        j = json.load(open(f))
        k = os.path.basename(f)[:-5]
        R[k] = {"logits": np.array(j["test_logits"]), "labels": np.array(j["test_labels"]),
                "files": j["test_files"], "idx": j["test_idx"], "job": j.get("job", {}),
                "f1": j.get("test_macro_f1")}
    return R


def config_runs(R):
    """Map configuration name -> list of run keys (one per seed)."""
    C = {}
    for m in MODELS:
        if m == "mambaout_base":
            C["mambaout_base|U"] = ["holdout__mambaout_base__U__s%d" % s for s in SEEDS]
            C["mambaout_base|T"] = ["ms__mambaout_base__s%d" % s for s in SEEDS]
        else:
            C[m + "|U"] = ["ms__%s__s%d" % (m, s) for s in SEEDS]
            if m in ("vgg16", "resnet50"):
                row = "r6_vgg16_full_schedule" if m == "vgg16" else "r7_resnet50_full_schedule"
                C[m + "|T"] = (["abl__%s__s42" % row]
                               + ["holdout__%s__T__s%d" % (m, s) for s in (123, 2024)])
            else:
                C[m + "|T"] = ["holdout__%s__T__s%d" % (m, s) for s in SEEDS]
    for row in ("r1_mambaout_base_no_two_stage", "r2_mambaout_base_no_mixup",
                "r3_mambaout_base_no_label_smoothing", "r4_mambaout_base_baseline_lr",
                "r5_mambaout_base_baseline_wd", "r8_mambaout_base_random_init"):
        C["abl|" + row] = ["abl__%s__s42" % row] + ["abl__%s__s%d" % (row, s) for s in (123, 2024)]
    return {k: [r for r in v if r in R] for k, v in C.items()}


# metrics
def correct(R, k):
    return (R[k]["logits"].argmax(1) == R[k]["labels"]).astype(float)


def macro_f1(y, p, n=6):
    f = []
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def per_class(y, p, n=6):
    out = []
    N = len(y)
    for c in range(n):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c)); tn = N - tp - fp - fn
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        spec = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = (tp * tn - fp * fn) / den if den else 0.0
        out.append({"precision": prec, "recall": rec, "specificity": spec, "f1": f1,
                    "mcc": mcc, "support": int(tp + fn)})
    return out


def multiclass_mcc(y, p, n=6):
    C = np.zeros((n, n))
    for a, b in zip(y, p):
        C[a, b] += 1
    t = C.sum(1); pr = C.sum(0); c = np.trace(C); s = C.sum()
    num = c * s - np.dot(t, pr)
    den = math.sqrt((s * s - np.dot(pr, pr)) * (s * s - np.dot(t, t)))
    return float(num / den) if den else 0.0


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def mcnemar_exact(a, b):
    """a,b: 0/1 correctness vectors. b_ = a right & b wrong; c_ = reverse."""
    b_ = int(np.sum((a == 1) & (b == 0))); c_ = int(np.sum((a == 0) & (b == 1)))
    n = b_ + c_
    p = 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b_, c_), n, 0.5))
    return b_, c_, p


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps)
    order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def signflip(d, n_perm=200000):
    d = np.asarray(d, float); obs = abs(d.mean())
    if np.allclose(d, 0):
        return 1.0
    nz = d[d != 0]
    cnt = 0; done = 0; B = 20000
    while done < n_perm:
        s = RNG.choice([-1.0, 1.0], size=(B, len(nz)))
        cnt += np.sum(np.abs((s * nz).sum(1) / len(d)) >= obs - 1e-12)
        done += B
    return float((cnt + 1) / (done + 1))


def boot_ci(d, B=20000):
    d = np.asarray(d, float); n = len(d)
    idx = RNG.integers(0, n, size=(B, n))
    m = d[idx].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def mde_paired(p_disc, n, alpha=0.05, power=0.8):
    za = stats.norm.ppf(1 - alpha / 2); zb = stats.norm.ppf(power)
    return 100 * (za + zb) * math.sqrt(p_disc / n)


def gee_vs_ref(R, ref_keys, other_keys):
    """GEE logistic, correctness ~ is_other, clustered by image."""
    try:
        import statsmodels.api as sm
        from statsmodels.genmod.cov_struct import Exchangeable
    except Exception as e:
        return {"error": str(e)}
    y, x, g = [], [], []
    for keys, flag in ((ref_keys, 0), (other_keys, 1)):
        for k in keys:
            c = correct(R, k)
            y.extend(c); x.extend([flag] * len(c)); g.extend(range(len(c)))
    X = sm.add_constant(np.array(x, float))
    try:
        res = sm.GEE(np.array(y), X, groups=np.array(g), family=sm.families.Binomial(),
                     cov_struct=Exchangeable()).fit()
        b, se, p = float(res.params[1]), float(res.bse[1]), float(res.pvalues[1])
        return {"log_or": b, "or": math.exp(b), "or_ci": [math.exp(b - 1.96 * se), math.exp(b + 1.96 * se)],
                "p": p}
    except Exception as e:
        return {"error": str(e)[:200]}


def summarise_config(R, keys):
    accs = [100 * correct(R, k).mean() for k in keys]
    f1s = [macro_f1(R[k]["labels"], R[k]["logits"].argmax(1)) for k in keys]
    k_tot = sum(int(correct(R, k).sum()) for k in keys); n_tot = sum(len(R[k]["labels"]) for k in keys)
    return {"n_seeds": len(keys), "runs": keys, "acc": accs, "f1": f1s,
            "acc_mean": float(np.mean(accs)) if accs else None,
            "acc_sd1": float(np.std(accs, ddof=1)) if len(accs) > 1 else None,
            "acc_sd0": float(np.std(accs, ddof=0)) if accs else None,
            "f1_mean": float(np.mean(f1s)) if f1s else None,
            "f1_sd1": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else None,
            "f1_sd0": float(np.std(f1s, ddof=0)) if f1s else None,
            "pooled_wilson": wilson(k_tot, n_tot) if n_tot else None}


def main():
    R = load_runs()
    C = config_runs(R)
    out = {"configs": {}}
    L = []

    def emit(s=""):
        aprint(s); L.append(s)

    for name, keys in C.items():
        if keys:
            out["configs"][name] = summarise_config(R, keys)

    # A: benchmark table under one recipe
    emit("=" * 96)
    emit("A. HOLD-OUT BENCHMARK, ONE RECIPE (U) FOR ALL 13 MODELS, n=131, 3 seeds")
    emit("=" * 96)
    rows = []
    for m in MODELS:
        s = out["configs"].get(m + "|U")
        if s and s["n_seeds"]:
            rows.append((m, s))
    rows.sort(key=lambda t: -t[1]["acc_mean"])
    emit("%-17s %5s %18s %18s %18s  %s" % ("model", "seeds", "acc mean+/-SD(n-1)",
                                         "macroF1 mean+/-SD", "pooled Wilson95", "per-seed acc"))
    for m, s in rows:
        emit("%-17s %5d %10.2f +/- %-5s %10.4f +/- %-6s  [%5.1f, %5.1f]   %s" % (
            NICE[m], s["n_seeds"], s["acc_mean"], "%.2f" % s["acc_sd1"] if s["acc_sd1"] is not None else "-",
            s["f1_mean"], "%.4f" % s["f1_sd1"] if s["f1_sd1"] is not None else "-",
            s["pooled_wilson"][0], s["pooled_wilson"][1], " ".join("%.2f" % a for a in s["acc"])))
    emit("")
    for extra in ("mambaout_base|T",):
        s = out["configs"].get(extra)
        if s:
            emit("for reference, %-22s %.2f +/- %.2f (n-1), F1 %.4f" % (extra, s["acc_mean"], s["acc_sd1"], s["f1_mean"]))
    emit("")

    # B: paired tests
    out["paired"] = {}
    for ref in ("mambaout_base|U", "mambaout_base|T"):
        rk = C.get(ref, [])
        if len(rk) < 3:
            continue
        emit("=" * 96)
        emit("B. PAIRED TESTS, reference %s against every other model under recipe U" % ref)
        emit("=" * 96)
        others = [m for m in MODELS if m != "mambaout_base" and len(C.get(m + "|U", [])) == 3]
        res = {}
        # B1 per seed
        for si, s in enumerate(SEEDS):
            ps, tmp = [], []
            for m in others:
                a = correct(R, rk[si]); b = correct(R, C[m + "|U"][si])
                b_, c_, p = mcnemar_exact(a, b); ps.append(p)
                tmp.append((m, 100 * (a.mean() - b.mean()), b_, c_, p))
            adj = holm(ps)
            res["seed%d" % s] = [{"model": m, "delta": d, "b": b_, "c": c_, "p": p, "p_holm": q}
                                 for (m, d, b_, c_, p), q in zip(tmp, adj)]
        # B2 pooled over seeds
        ps, tmp = [], []
        ca = np.mean([correct(R, k) for k in rk], axis=0)
        for m in others:
            cb = np.mean([correct(R, k) for k in C[m + "|U"]], axis=0)
            d = 100 * (ca - cb)
            p = signflip(d); lo, hi = boot_ci(d)
            g = gee_vs_ref(R, rk, C[m + "|U"])
            ps.append(p); tmp.append((m, float(d.mean()), lo, hi, p, g))
        adj = holm(ps)
        res["pooled"] = [{"model": m, "delta": d, "ci": [lo, hi], "p": p, "p_holm": q, "gee": g}
                         for (m, d, lo, hi, p, g), q in zip(tmp, adj)]
        emit("%-17s %8s %17s %9s %9s | %-35s | %s" % ("contrast", "delta", "95% CI (images)",
                                                     "perm p", "Holm p", "per-seed McNemar b/c p(Holm)",
                                                     "GEE OR [95% CI]"))
        for i, r in enumerate(res["pooled"]):
            ss = []
            for s in SEEDS:
                q = res["seed%d" % s][i]
                ss.append("%d/%d %.2f" % (q["b"], q["c"], q["p_holm"]))
            g = r["gee"]
            gs = ("%.2f [%.2f,%.2f]" % (g["or"], g["or_ci"][0], g["or_ci"][1])) if "or" in g else "-"
            emit("vs %-14s %+7.2f  [%+6.2f,%+6.2f] %9.4f %9.4f | %-35s | %s" % (
                NICE[r["model"]], r["delta"], r["ci"][0], r["ci"][1], r["p"], r["p_holm"], "; ".join(ss), gs))
        emit("delta = reference minus comparator, accuracy points, mean over seeds and images.")
        emit("GEE OR < 1 means the comparator has lower odds of a correct prediction.")
        emit("")
        out["paired"][ref] = res

    # C: factorial
    emit("=" * 96)
    emit("C. BACKBONE x RECIPE FACTORIAL (3 seeds per cell where available)")
    emit("=" * 96)
    fact = []
    for m in MODELS:
        u = out["configs"].get(m + "|U"); t = out["configs"].get(m + "|T")
        if u and t and u["n_seeds"] == 3 and t["n_seeds"] == 3:
            w = stats.ttest_ind(t["acc"], u["acc"], equal_var=False)
            # image-level recipe effect: seed-averaged correctness, T minus U, per image
            dimg = 100 * (np.mean([correct(R, k) for k in t["runs"]], axis=0)
                          - np.mean([correct(R, k) for k in u["runs"]], axis=0))
            pimg = signflip(dimg, 100000); lo, hi = boot_ci(dimg)
            fact.append({"model": m, "U": u["acc_mean"], "T": t["acc_mean"], "delta": t["acc_mean"] - u["acc_mean"],
                         "U_sd": u["acc_sd1"], "T_sd": t["acc_sd1"], "welch_p": float(w.pvalue),
                         "perm_p": float(pimg), "ci": [float(lo), float(hi)],
                         "U_f1": u["f1_mean"], "T_f1": t["f1_mean"], "_dimg": dimg})
            emit("%-17s U %6.2f +/- %4.2f   T %6.2f +/- %4.2f   T-U %+6.2f  Welch p %.3f  image-perm p %.4f  CI [%+.2f,%+.2f]" % (
                NICE[m], u["acc_mean"], u["acc_sd1"], t["acc_mean"], t["acc_sd1"],
                t["acc_mean"] - u["acc_mean"], w.pvalue, pimg, lo, hi))
    # does recipe T help MambaOut-Base more than it helps each other backbone?
    # per image: (T-U)_MambaOut-Base - (T-U)_other, sign-flip test, Holm across contrasts
    ref_cell = next((f for f in fact if f["model"] == "mambaout_base"), None)
    did = []
    if ref_cell:
        tmp = []
        for f in fact:
            if f["model"] == "mambaout_base":
                continue
            dd = ref_cell["_dimg"] - f["_dimg"]
            lo, hi = boot_ci(dd)
            tmp.append({"model": f["model"], "did": float(dd.mean()), "ci": [float(lo), float(hi)],
                        "p": float(signflip(dd, 100000))})
        for r_, q in zip(tmp, holm([r_["p"] for r_ in tmp])):
            r_["p_holm"] = float(q); did.append(r_)
            emit("interaction vs %-13s (T-U)_MO-B - (T-U)_other %+6.2f  CI [%+.2f,%+.2f]  p %.4f  Holm %.4f" % (
                NICE[r_["model"]], r_["did"], r_["ci"][0], r_["ci"][1], r_["p"], r_["p_holm"]))
    for f in fact:
        f.pop("_dimg", None)
    out["factorial"] = {"cells": fact, "interaction_vs_mambaout": did}
    if len(fact) >= 2:
        try:
            import pandas as pd
            import statsmodels.formula.api as smf
            from statsmodels.stats.anova import anova_lm
            recs = []
            for f in fact:
                for rc in ("U", "T"):
                    for a in out["configs"][f["model"] + "|" + rc]["acc"]:
                        recs.append({"acc": a, "backbone": f["model"], "recipe": rc})
            df = pd.DataFrame(recs)
            # string columns are categorical in patsy; C() is avoided because a
            # local dict named C would shadow patsy's C() in the formula namespace
            fit = smf.ols("acc ~ backbone * recipe", data=df).fit()
            an = anova_lm(fit, typ=2).rename(index={"backbone": "C(backbone)", "recipe": "C(recipe)",
                                                    "backbone:recipe": "C(backbone):C(recipe)"})
            out["factorial"]["anova"] = {k: {"F": float(an.loc[k, "F"]), "p": float(an.loc[k, "PR(>F)"]),
                                             "df": float(an.loc[k, "df"])}
                                         for k in an.index if k != "Residual"}
            out["factorial"]["anova"]["residual_df"] = float(an.loc["Residual", "df"])
            emit("")
            emit("two-way ANOVA (type II) on run accuracy:")
            for k, v in out["factorial"]["anova"].items():
                if k != "residual_df":
                    emit("  %-28s F(%d,%d) = %6.2f  p = %.4f" % (k, v["df"], out["factorial"]["anova"]["residual_df"],
                                                                v["F"], v["p"]))
            # MambaOut-Base vs each other backbone within each recipe (seed-pooled, per image)
            within = {}
            for rc in ("U", "T"):
                ref_k = out["configs"]["mambaout_base|" + rc]["runs"]
                cr = np.mean([correct(R, k) for k in ref_k], axis=0)
                tmp = []
                for f in fact:
                    if f["model"] == "mambaout_base":
                        continue
                    co = np.mean([correct(R, k) for k in out["configs"][f["model"] + "|" + rc]["runs"]], axis=0)
                    dd = 100 * (cr - co); lo, hi = boot_ci(dd)
                    tmp.append({"model": f["model"], "delta": float(dd.mean()), "ci": [float(lo), float(hi)],
                                "p": float(signflip(dd, 100000))})
                for r_, q in zip(tmp, holm([r_["p"] for r_ in tmp])):
                    r_["p_holm"] = float(q)
                    emit("within recipe %s: MambaOut-Base - %-12s %+6.2f  CI [%+.2f,%+.2f]  p %.4f  Holm %.4f" % (
                        rc, NICE[r_["model"]], r_["delta"], r_["ci"][0], r_["ci"][1], r_["p"], r_["p_holm"]))
                within[rc] = tmp
            out["factorial"]["within_recipe"] = within
        except Exception as e:
            emit("ANOVA failed: %s" % str(e)[:120])
    emit("")

    # D: ablation
    emit("=" * 96)
    emit("D. MULTI-SEED ABLATION OF MambaOut-Base (reference = full recipe T, seeds 42/123/2024)")
    emit("=" * 96)
    ref = out["configs"].get("mambaout_base|T")
    out["ablation"] = []
    rowsD = [("abl|r1_mambaout_base_no_two_stage", "- head-only warm-up"),
             ("abl|r2_mambaout_base_no_mixup", "- MixUp"),
             ("abl|r3_mambaout_base_no_label_smoothing", "- label smoothing"),
             ("abl|r4_mambaout_base_baseline_lr", "lr 1e-4 -> 2e-4"),
             ("abl|r5_mambaout_base_baseline_wd", "wd 0.01 -> 0.05"),
             ("mambaout_base|U", "all five removed (= recipe U)"),
             ("abl|r8_mambaout_base_random_init", "- ImageNet init (random)")]
    if ref:
        emit("reference: %.2f +/- %.2f  F1 %.4f" % (ref["acc_mean"], ref["acc_sd1"], ref["f1_mean"]))
        for key, lab in rowsD:
            s = out["configs"].get(key)
            if not s or not s["n_seeds"]:
                continue
            n = s["n_seeds"]
            d = s["acc_mean"] - ref["acc_mean"]
            p = float(stats.ttest_ind(s["acc"], ref["acc"], equal_var=False).pvalue) if n >= 2 else None
            paired = [a - b for a, b in zip(s["acc"], ref["acc"])]
            # image-level pooled test against the reference
            ca = np.mean([correct(R, k) for k in s["runs"]], axis=0)
            cr = np.mean([correct(R, k) for k in ref["runs"]], axis=0)
            dd = 100 * (ca - cr); pp = signflip(dd, 100000) if n >= 2 else None
            lo, hi = boot_ci(dd) if n >= 2 else (None, None)
            out["ablation"].append({"row": key, "label": lab, "n": n, "acc": s["acc"], "mean": s["acc_mean"],
                                    "sd": s["acc_sd1"], "f1": s["f1_mean"], "delta": d, "welch_p": p,
                                    "per_seed_delta": paired, "perm_p": pp, "ci": [lo, hi]})
            emit("%-32s n=%d  %6.2f +/- %-5s F1 %.4f  delta %+6.2f  Welch p %s  image-perm p %s  CI %s" % (
                lab, n, s["acc_mean"], "%.2f" % s["acc_sd1"] if s["acc_sd1"] is not None else "-", s["f1_mean"], d,
                "%.3f" % p if p is not None else "-", "%.4f" % pp if pp is not None else "-",
                "[%+.2f,%+.2f]" % (lo, hi) if lo is not None else "-"))
    emit("")

    # E: per-class
    emit("=" * 96)
    emit("E. PER-CLASS METRICS, mean +/- SD over seeds; seed-summed confusion matrix")
    emit("=" * 96)
    out["per_class"] = {}
    for name in ("mambaout_base|U", "mambaout_base|T", "ckptA"):
        keys = ["ckptA__mambaout_base"] if name == "ckptA" else C.get(name, [])
        keys = [k for k in keys if k in R]
        if not keys:
            continue
        pcs = [per_class(R[k]["labels"], R[k]["logits"].argmax(1)) for k in keys]
        cm = np.zeros((6, 6), int)
        for k in keys:
            for a, b in zip(R[k]["labels"], R[k]["logits"].argmax(1)):
                cm[a, b] += 1
        agg = {}
        for ci, cn in enumerate(CLASSES):
            agg[cn] = {m: [float(np.mean([p[ci][m] for p in pcs])),
                           float(np.std([p[ci][m] for p in pcs], ddof=1)) if len(pcs) > 1 else 0.0]
                       for m in ("precision", "recall", "specificity", "f1", "mcc")}
            agg[cn]["support"] = pcs[0][ci]["support"]
        mccs = [multiclass_mcc(R[k]["labels"], R[k]["logits"].argmax(1)) for k in keys]
        out["per_class"][name] = {"runs": keys, "classes": agg, "confusion_sum": cm.tolist(),
                                  "multiclass_mcc": [float(np.mean(mccs)), float(np.std(mccs, ddof=1)) if len(mccs) > 1 else 0.0]}
        emit("%s  (%d run%s; multiclass MCC %.4f)" % (name, len(keys), "s" if len(keys) > 1 else "", np.mean(mccs)))
        emit("  %-18s %13s %13s %13s %13s %13s %4s" % ("class", "precision", "recall", "specificity", "F1", "MCC", "n"))
        for cn in CLASSES:
            a = agg[cn]
            emit("  %-18s %s %4d" % (cn, " ".join("%6.3f+/-%.3f" % tuple(a[m]) for m in
                                                ("precision", "recall", "specificity", "f1", "mcc")), a["support"]))
        emit("  confusion (rows true, cols predicted), summed over runs:")
        for ci, cn in enumerate(CLASSES):
            emit("    %-18s %s" % (cn, " ".join("%4d" % v for v in cm[ci])))
        emit("")

    # F: cross-validation
    emit("=" * 96)
    emit("F. FIVE-FOLD CV, recipe U, inner-validation selection, pooled over 869 images")
    emit("=" * 96)
    cv = {}
    for m in MODELS:
        ks = ["cv__%s__U__f%d" % (m, k) for k in range(5)]
        if all(k in R for k in ks):
            idx = np.concatenate([np.array(R[k]["idx"]) for k in ks])
            lab = np.concatenate([R[k]["labels"] for k in ks])
            pred = np.concatenate([R[k]["logits"].argmax(1) for k in ks])
            order = np.argsort(idx)
            fa = [100 * correct(R, k).mean() for k in ks]
            cv[m] = {"idx": idx[order], "labels": lab[order], "pred": pred[order], "fold_acc": fa}
    out["cv"] = {}
    if cv:
        emit("%-17s %16s %10s %10s %18s  %s" % ("model", "fold mean+/-SD", "pooled", "macro F1", "Wilson95", "per-fold"))
        for m in sorted(cv, key=lambda q: -np.mean(cv[q]["fold_acc"])):
            v = cv[m]; c = (v["pred"] == v["labels"]); n = len(c)
            w = wilson(int(c.sum()), n)
            out["cv"][m] = {"fold_acc": v["fold_acc"], "mean": float(np.mean(v["fold_acc"])),
                            "sd": float(np.std(v["fold_acc"], ddof=1)), "pooled": float(100 * c.mean()),
                            "macro_f1": macro_f1(v["labels"], v["pred"]), "wilson": w, "n": n,
                            "per_class": per_class(v["labels"], v["pred"])}
            emit("%-17s %8.2f +/- %-5.2f %10.2f %10.4f  [%5.1f, %5.1f]   %s" % (
                NICE[m], np.mean(v["fold_acc"]), np.std(v["fold_acc"], ddof=1), 100 * c.mean(),
                out["cv"][m]["macro_f1"], w[0], w[1], " ".join("%.2f" % a for a in v["fold_acc"])))
        if "mambaout_base" in cv:
            emit("")
            emit("exact McNemar on pooled CV predictions, MambaOut-Base vs each, Holm across contrasts:")
            a = (cv["mambaout_base"]["pred"] == cv["mambaout_base"]["labels"]).astype(int)
            ps, tmp = [], []
            for m in cv:
                if m == "mambaout_base":
                    continue
                assert np.array_equal(cv[m]["idx"], cv["mambaout_base"]["idx"])
                b = (cv[m]["pred"] == cv[m]["labels"]).astype(int)
                b_, c_, p = mcnemar_exact(a, b); ps.append(p)
                tmp.append((m, 100 * (a.mean() - b.mean()), b_, c_, p))
            adj = holm(ps)
            out["cv_boot"] = {}
            for m in cv:
                if m == "mambaout_base":
                    continue
                b = (cv[m]["pred"] == cv[m]["labels"]).astype(float)
                d = 100 * (a.astype(float) - b)
                lo, hi = boot_ci(d)
                out["cv_boot"][m] = {"delta": float(d.mean()), "ci": [lo, hi]}
            out["cv"]["_mcnemar"] = []
            for (m, d, b_, c_, p), q in sorted(zip(tmp, adj), key=lambda t: t[0][1]):
                out["cv"]["_mcnemar"].append({"model": m, "delta": d, "b": b_, "c": c_, "p": p, "p_holm": q})
                emit("  vs %-16s delta %+6.2f  b=%3d c=%3d  p %.4f  Holm %.4f" % (NICE[m], d, b_, c_, p, q))
    else:
        emit("no complete CV model yet")
    emit("")

    # G: power
    emit("=" * 96)
    emit("G. MINIMUM DETECTABLE DIFFERENCE (paired, alpha 0.05, power 0.80)")
    emit("=" * 96)
    disc = []
    # discordance between the benchmark configuration (MambaOut-Base, recipe U) and every
    # other model under recipe U, matched by seed
    base = C.get("mambaout_base|U", [])
    for m in MODELS:
        if m == "mambaout_base":
            continue
        for i, k in enumerate(C.get(m + "|U", [])):
            if i < len(base):
                disc.append(np.mean(correct(R, base[i]) != correct(R, k)))
    if disc:
        pdisc = float(np.median(disc))
        out["mde"] = {"median_discordance": pdisc, "n131": mde_paired(pdisc, 131), "n869": mde_paired(pdisc, 869)}
        emit("median discordant fraction %.3f -> MDE %.1f points at n=131, %.1f points at n=869"
             % (pdisc, out["mde"]["n131"], out["mde"]["n869"]))
    emit("")

    ajson(os.path.join(RES, "stats.json"), out)
    awrite(os.path.join(RES, "stats.txt"), "\n".join(L) + "\n")
    aprint("wrote %s/stats.{json,txt}" % RES)


if __name__ == "__main__":
    main()
