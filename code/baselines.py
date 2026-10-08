"""Train the additional benchmark architectures under the shared protocol.

These models use the same split, augmentation, optimiser and three seeds as
multiseed.py, so their results belong in the same table: Swin-T
(swin_tiny_patch4_window7_224), VMamba-T (official ImageNet checkpoint),
MobileNetV3-L, ConvNeXt-T, EfficientNetV2-S and MaxViT-T.

Pretrained weights are pinned to ImageNet-1K in common.MODEL_ZOO. With timm
1.0.28 some bare model names load other weights: mobilenetv3_large_100 loads
ImageNet-21k weights and convnext_tiny loads DINOv3 weights trained on 1.7
billion images. That would break the rule that every model starts from
ImageNet-1K and would favour both models.

LocalVMamba-T is left out because no ImageNet checkpoint has been released: the
README of github.com/hunto/LocalMamba lists it as "retraining..." and the
expected file local_vssm_tiny.ckpt returns HTTP 404. Training it from random
initialisation would not be a fair comparison.

VMamba needs its fused CUDA kernel (selective_scan_cuda_oflex), which is built
only in the separate vmamba environment; without it one training step takes
about 41 s instead of 0.11 s. The split fingerprint (2b435cfea84a8a62) and the
608/130/131 counts were checked to be identical in both environments.

    conda activate pv
    python baselines.py --models mobilenetv3_l convnext_tiny ...
    ~/miniforge3/envs/vmamba/bin/python baselines.py --models vmamba_tiny
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODEL_ZOO, RESULTS, aprint, register_builder  # noqa: E402

VMAMBA_REPO = os.path.expanduser("~/VMamba/classification")
VMAMBA_CKPT = os.path.expanduser("~/ckpts/vssm1_tiny_0230s_ckpt_epoch_264.pth")
LOCALMAMBA_REPO = os.path.expanduser("~/LocalMamba/classification")
LOCALVMAMBA_CKPT_CANDIDATES = [
    os.path.expanduser("~/ckpts/local_vssm_tiny.ckpt"),
    os.path.expanduser("~/ckpts/local_vssm_tiny_ckpt.pth"),
]

MODELS_F = ["mobilenetv3_l", "convnext_tiny", "efficientnetv2_s",
            "maxvit_tiny", "localvmamba_tiny"]

VMAMBA_T_CFG = dict(
    depths=[2, 2, 8, 2], dims=96, drop_path_rate=0.2, patch_size=4, in_chans=3,
    ssm_d_state=1, ssm_ratio=1.0, ssm_dt_rank="auto", ssm_conv=3,
    ssm_conv_bias=False, forward_type="v05_noz", mlp_ratio=4.0,
    downsample_version="v3", patchembed_version="v2", norm_layer="ln2d",
)


def kernel_available():
    try:
        import torch  # noqa: F401
        import selective_scan_cuda_oflex  # noqa: F401
        return True
    except Exception:
        return False


def build_vmamba_tiny(num_classes=6, pretrained=True):
    if VMAMBA_REPO not in sys.path:
        sys.path.insert(0, VMAMBA_REPO)
    from models.vmamba import VSSM
    model = VSSM(num_classes=1000, **VMAMBA_T_CFG)
    if not pretrained:
        raise RuntimeError("refusing to build VMamba-T without pretrained weights")
    if not os.path.isfile(VMAMBA_CKPT):
        raise FileNotFoundError("VMamba checkpoint missing: %s" % VMAMBA_CKPT)
    ck = torch.load(VMAMBA_CKPT, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if len(missing) > 4:
        raise RuntimeError("VMamba checkpoint loaded badly: %d missing" % len(missing))
    aprint("[vmamba] loaded ImageNet checkpoint: missing=%d unexpected=%d"
           % (len(missing), len(unexpected)))
    in_f = model.classifier.head.in_features
    model.classifier.head = torch.nn.Linear(in_f, num_classes)
    return model


def build_localvmamba_tiny(num_classes=6, pretrained=True):
    """Attempt LocalVMamba-T. Fails loudly if no official checkpoint exists,
    rather than silently training from random init."""
    found = [p for p in LOCALVMAMBA_CKPT_CANDIDATES if os.path.isfile(p)]
    if not found:
        raise FileNotFoundError(
            "LocalVMamba-T has NO public ImageNet checkpoint. The official repo "
            "lists its checkpoint as 'retraining...' and "
            "releases/download/v1.0.0/local_vssm_tiny.ckpt returns HTTP 404. "
            "Only LocalVMamba-S is released. Skipping rather than training from "
            "random init, which would invalidate the comparison.")
    if not os.path.isdir(LOCALMAMBA_REPO):
        raise FileNotFoundError("LocalMamba repo not found at %s" % LOCALMAMBA_REPO)
    if LOCALMAMBA_REPO not in sys.path:
        sys.path.insert(0, LOCALMAMBA_REPO)
    from models import build_model as lm_build  # noqa: F401
    raise RuntimeError(
        "a LocalVMamba-T checkpoint was found at %s but the loading path for it "
        "has not been validated; refusing to proceed silently" % found[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--out-dir", default=os.path.join(RESULTS, "extended"))
    ap.add_argument("--run-dir", default=os.path.expanduser("~/pv_runs_ext"))
    ap.add_argument("--models", nargs="*", default=MODELS_F)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 2024])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    register_builder("vmamba_tiny", build_vmamba_tiny)
    register_builder("localvmamba_tiny", build_localvmamba_tiny)
    MODEL_ZOO.setdefault("vmamba_tiny", ("VSSM vssm1_tiny_0230s (official repo)", None))
    MODEL_ZOO.setdefault("localvmamba_tiny", ("LocalVMamba-T (official repo)", None))

    aprint("=" * 78)
    aprint("EXTENDED BASELINES")
    aprint("=" * 78)
    aprint("torch %s | python %d.%d" % (torch.__version__,
                                        sys.version_info[0], sys.version_info[1]))
    aprint("selective_scan_cuda_oflex available: %s"
           % ("YES" if kernel_available() else "NO"))

    models = list(args.models)

    # LocalVMamba-T: establish up front that it cannot be run, and say why,
    # rather than discovering it 3 runs in.
    if "localvmamba_tiny" in models:
        found = [p for p in LOCALVMAMBA_CKPT_CANDIDATES if os.path.isfile(p)]
        if not found:
            aprint("")
            aprint("SKIPPING localvmamba_tiny: no public ImageNet checkpoint.")
            aprint("  The official repo lists LocalVMamba-T's checkpoint as")
            aprint("  'retraining...' and local_vssm_tiny.ckpt returns HTTP 404.")
            aprint("  Only LocalVMamba-S is released. Not training from random")
            aprint("  init, which would invalidate the comparison.")
            aprint("")
            models = [m for m in models if m != "localvmamba_tiny"]

    if "vmamba_tiny" in models and not kernel_available():
        aprint("")
        aprint("SKIPPING vmamba_tiny in this interpreter: the fused selective-scan")
        aprint("kernel is not importable, which makes a step cost 41.2 s instead")
        aprint("of 0.114 s. Run it under ~/miniforge3/envs/vmamba/bin/python.")
        aprint("")
        models = [m for m in models if m != "vmamba_tiny"]

    if not models:
        aprint("nothing left to run; exiting")
        return 1

    aprint("models to train: %s" % ", ".join(models))
    aprint("")

    import multiseed as rm
    rm.EPOCHS = args.epochs
    sys.argv = [
        "multiseed.py",
        "--data", args.data,
        "--out-dir", args.out_dir,
        "--run-dir", args.run_dir,
        "--workers", str(args.workers),
        "--epochs", str(args.epochs),
        "--models"] + models + [
        "--seeds"] + [str(s) for s in args.seeds]
    rm.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
