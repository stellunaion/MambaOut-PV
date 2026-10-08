"""Linear probes on frozen foundation-model backbones.

Three backbones are kept frozen: DINOv2 ViT-S/14 and ViT-B/14
(vit_small/base_patch14_dinov2.lvd142m) and the CLIP ViT-B/16 image encoder
(vit_base_patch16_clip_224.openai). Each image is resized to 224 x 224 like the
input of every other model, and its feature is the class token concatenated
with the mean patch token, as in DINOv2's own linear evaluation.

The classifier is a multinomial logistic regression with balanced class
weights. Its regularisation strength C is chosen on the validation split, or on
the inner validation split of each fold in cross-validation, never on test
images. Only 6 x (feature size + 1) parameters are trained, 4.6k to 9.2k.

Results are reported on the fixed 608/130/131 split and in five-fold
cross-validation with the folds in splits/folds.csv. Runs on the CPU.
"""

import argparse
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, PVDataset, aprint, ajson, make_split, split_fingerprint  # noqa: E402
import train as rr  # noqa: E402

BACKBONES = {"dinov2_s": "vit_small_patch14_dinov2.lvd142m",
             "dinov2_b": "vit_base_patch14_dinov2.lvd142m",
             "clip_b16": "vit_base_patch16_clip_224.openai"}
CS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
OUT = os.path.join(RESULTS, "probes.json")


@torch.no_grad()
def features(name, split):
    import timm
    from torchvision import transforms
    kw = {"img_size": 224} if "dinov2" in name else {}
    m = timm.create_model(BACKBONES[name], pretrained=True, num_classes=0, **kw).eval()
    cfg = timm.data.resolve_data_config({}, model=m)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(cfg["mean"], cfg["std"])])
    ds = PVDataset(split["samples"], np.arange(len(split["samples"])), tf)
    F = []
    for s in range(0, len(ds), 32):
        x = torch.stack([ds[i][0] for i in range(s, min(s + 32, len(ds)))])
        t = m.forward_features(x)
        npt = getattr(m, "num_prefix_tokens", 1)
        f = torch.cat([t[:, 0], t[:, npt:].mean(1)], 1)
        F.append(f.numpy())
    return np.concatenate(F)


def fit_eval(X, y, tr, va, te):
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        clf.fit(Xs[tr], y[tr])
        a = (clf.predict(Xs[va]) == y[va]).mean()
        if best is None or a > best[0]:
            best = (a, C, clf)
    p = best[2].predict(Xs[te])
    return p, best[1], float(best[0])


def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    split = make_split(args.data, verbose=False)
    assert split_fingerprint(split) == "2b435cfea84a8a62"
    folds = rr.cv_folds(split)
    y = split["y"]
    out = {"cv_fingerprint": rr.cv_fingerprint(split, folds), "models": {}}
    for name in BACKBONES:
        cache = os.path.join(RESULTS, "feat_%s.npy" % name)
        X = np.load(cache) if os.path.isfile(cache) else features(name, split)
        np.save(cache, X)
        p, C, va = fit_eval(X, y, split["train_idx"], split["val_idx"], split["test_idx"])
        yt = y[split["test_idx"]]
        rec = {"backbone": BACKBONES[name], "feat_dim": int(X.shape[1]),
               "trainable_params": int(6 * (X.shape[1] + 1)),
               "holdout": {"acc": float(100 * (p == yt).mean()), "macro_f1": macro_f1(yt, p),
                           "C": C, "val_acc": 100 * va, "pred": p.tolist()}}
        P = np.zeros(len(y), int); fa = []
        for f in folds:
            pf, Cf, _ = fit_eval(X, y, f["train_idx"], f["val_idx"], f["test_idx"])
            P[f["test_idx"]] = pf
            fa.append(float(100 * (pf == y[f["test_idx"]]).mean()))
        rec["cv"] = {"fold_acc": fa, "mean": float(np.mean(fa)), "sd": float(np.std(fa, ddof=1)),
                     "pooled": float(100 * (P == y).mean()), "macro_f1": macro_f1(y, P),
                     "pred": P.tolist()}
        out["models"][name] = rec
        aprint("%-9s dim %4d | hold-out %.2f%% F1 %.4f (C=%g) | CV %.2f +/- %.2f pooled %.2f F1 %.4f"
               % (name, X.shape[1], rec["holdout"]["acc"], rec["holdout"]["macro_f1"], C,
                  rec["cv"]["mean"], rec["cv"]["sd"], rec["cv"]["pooled"], rec["cv"]["macro_f1"]))
        ajson(OUT, out)


if __name__ == "__main__":
    main()
