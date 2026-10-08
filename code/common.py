"""Shared utilities for the PV fault classification experiments.

Everything written to the console or to files is plain ASCII, so the logs read
the same on every system ("+/-" instead of a plus-minus sign, "->" for arrows).

How the 869-image set is rebuilt: a recursive listing of the Faulty_solar_panel
folder finds 885 images, because Bird-drop contains a subfolder "New/" with 16
extra images, and there are also six desktop.ini files. The paper uses 869
images (608 train, 130 validation, 131 test). build_index() reproduces this by
listing each class folder without recursion and keeping image files only:
Bird-drop 191, Clean 193, Dusty 190, Electrical-damage 103, Physical-Damage 69
and Snow-Covered 123. Samples are ordered by class name and then by file name,
as torchvision's ImageFolder would order them without the "New/" folder, so the
split indices match the original run.
"""

import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

# folders of this package (the parent of code/), used by every script
PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PACKAGE, "results")
MASKS = os.path.join(PACKAGE, "masks")
PROVENANCE = os.path.join(PACKAGE, "provenance")

# Constants fixed by the manuscript protocol
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

SPLIT_SEED = 42          # random_state for both train_test_split calls
TEST_SIZE_1 = 0.30       # step 1: train vs temp
TEST_SIZE_2 = 0.50       # step 2: temp -> val vs test

EXPECTED_COUNTS = {"train": 608, "val": 130, "test": 131}
EXPECTED_TOTAL = 869
EXPECTED_CLASSES = [
    "Bird-drop", "Clean", "Dusty",
    "Electrical-damage", "Physical-Damage", "Snow-Covered",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Reference held-out test results of the earlier single-seed runs (n=131).
# Used only for consistency checking / reporting, never to alter behaviour.
# thop counts MACs, so this column is in GMACs.
REFERENCE_RESULTS = {
    "vgg16":           {"acc": 81.68, "f1": 0.82, "params_m": 134.285, "gmacs": 15.466, "ms": 10.34},
    "resnet50":        {"acc": 84.73, "f1": 0.87, "params_m": 23.520,  "gmacs": 4.132,  "ms": 10.31},
    "efficientnet_b0": {"acc": 86.26, "f1": 0.87, "params_m": 3.973,   "gmacs": 0.385,  "ms": 5.28},
    "vit_small":       {"acc": 86.26, "f1": 0.86, "params_m": 21.573,  "gmacs": 4.241,  "ms": 8.82},
    "swin_small":      {"acc": 89.31, "f1": 0.90, "params_m": 48.794,  "gmacs": 8.544,  "ms": 37.23},
    "mambaout_small":  {"acc": 87.79, "f1": 0.88, "params_m": 46.162,  "gmacs": 8.934,  "ms": 23.51},
    "mambaout_base":   {"acc": 88.55, "f1": 0.90, "params_m": 81.712,  "gmacs": 15.791, "ms": 22.59},
}

# model key -> (timm model name, checkpoint filename or None)
MODEL_ZOO = {
    "vgg16":           ("vgg16.tv_in1k",                    "best_vgg16_solar.pth"),
    "resnet50":        ("resnet50.tv_in1k",                 "best_resnet50_solar.pth"),
    "efficientnet_b0": ("efficientnet_b0.ra_in1k",          "best_efficientnet_solar.pth"),
    "vit_small":       ("vit_small_patch16_224.augreg_in1k", "best_vit_solar.pth"),
    "swin_small":      ("swin_small_patch4_window7_224.ms_in1k", "best_swin_solar.pth"),
    "swin_tiny":       ("swin_tiny_patch4_window7_224.ms_in1k",  None),
    "mambaout_small":  ("mambaout_small.in1k",              "best_mambaout_solar.pth"),
    "mambaout_base":   ("mambaout_base.in1k",               "best_mambaout_opt_solar.pth"),

    # Pretrained tags are pinned to ImageNet-1K. With bare names, timm would
    # load other weights for two of these models:
    #   mobilenetv3_large_100 -> .miil_in21k      (ImageNet-21k)
    #   convnext_tiny         -> .dinov3_lvd1689m (DINOv3, LVD-1689M)
    "mobilenetv3_l":   ("mobilenetv3_large_100.ra_in1k",    None),
    "convnext_tiny":   ("convnext_tiny.fb_in1k",            None),
    "efficientnetv2_s": ("tf_efficientnetv2_s.in1k",        None),
    "maxvit_tiny":     ("maxvit_tiny_tf_224.in1k",          None),
}


# ASCII enforcement
def ascii_only(s):
    """Return s with any non-ASCII character replaced, so nothing can raise
    UnicodeEncodeError on a cp1252 console."""
    if not isinstance(s, str):
        s = str(s)
    return s.encode("ascii", "replace").decode("ascii")


def aprint(*args, **kwargs):
    """print(), but guaranteed ASCII."""
    msg = " ".join(ascii_only(a) for a in args)
    print(msg, **kwargs)
    try:
        import sys
        sys.stdout.flush()
    except Exception:
        pass


def awrite(path, text):
    """Write text as strict ASCII, LF newlines."""
    with open(path, "w", encoding="ascii", errors="replace", newline="\n") as f:
        f.write(ascii_only(text))


def ajson(path, obj):
    """Dump JSON with ensure_ascii=True."""
    with open(path, "w", encoding="ascii", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=True, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


# Determinism
def set_seed(seed):
    """Seed every RNG and force deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    """DataLoader worker seeding, so augmentation order is reproducible."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# Dataset index + split
def build_index(root):
    """Non-recursive per-class listing. Returns (classes, samples).

    samples is a list of (abs_path, class_index), ordered class-major then
    filename-sorted. See module docstring for why this is non-recursive.
    """
    classes = sorted(
        d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
    )
    samples = []
    for ci, cname in enumerate(classes):
        cdir = os.path.join(root, cname)
        files = sorted(
            f for f in os.listdir(cdir)
            if os.path.isfile(os.path.join(cdir, f))
            and f.lower().endswith(IMG_EXTS)
        )
        for f in files:
            samples.append((os.path.join(cdir, f), ci))
    return classes, samples


def make_split(root, verbose=True):
    """Reproduce the paper's split exactly.

    Step 1: train_test_split(test_size=0.30, stratify=y, random_state=42)
    Step 2: train_test_split(temp, test_size=0.50, stratify=y_temp, random_state=42)

    Returns dict with classes, samples, and index arrays for train/val/test.
    """
    classes, samples = build_index(root)
    y = np.array([s[1] for s in samples])
    idx = np.arange(len(samples))

    tr_idx, tmp_idx = train_test_split(
        idx, test_size=TEST_SIZE_1, stratify=y, random_state=SPLIT_SEED
    )
    val_idx, test_idx = train_test_split(
        tmp_idx, test_size=TEST_SIZE_2, stratify=y[tmp_idx], random_state=SPLIT_SEED
    )

    out = {
        "root": os.path.abspath(root),
        "classes": classes,
        "samples": samples,
        "train_idx": np.sort(tr_idx),
        "val_idx": np.sort(val_idx),
        "test_idx": np.sort(test_idx),
        "y": y,
    }

    if verbose:
        aprint("[split] root      : %s" % out["root"])
        aprint("[split] classes   : %s" % ", ".join(classes))
        aprint("[split] total     : %d (expected %d)" % (len(samples), EXPECTED_TOTAL))
        aprint("[split] train/val/test = %d / %d / %d (expected %d / %d / %d)" % (
            len(tr_idx), len(val_idx), len(test_idx),
            EXPECTED_COUNTS["train"], EXPECTED_COUNTS["val"], EXPECTED_COUNTS["test"]))
        aprint("[split] fingerprint: %s" % split_fingerprint(out))
    return out


def split_fingerprint(split):
    """Stable hash of the exact split, so every script can prove it used the
    same partition. Hashes the ordered relative file paths per subset."""
    h = hashlib.sha256()
    root = split["root"]
    for name in ("train_idx", "val_idx", "test_idx"):
        h.update(name.encode("ascii"))
        for i in split[name]:
            rel = os.path.relpath(split["samples"][int(i)][0], root)
            h.update(rel.replace("\\", "/").encode("ascii", "replace"))
    return h.hexdigest()[:16]


def split_report(split):
    """Human-readable per-class breakdown of the split, ASCII table."""
    classes = split["classes"]
    y = split["y"]
    lines = []
    lines.append("Split protocol: sklearn train_test_split, stratified, random_state=%d" % SPLIT_SEED)
    lines.append("  step 1: test_size=%.2f -> train + temp" % TEST_SIZE_1)
    lines.append("  step 2: temp, test_size=%.2f -> val + test" % TEST_SIZE_2)
    lines.append("Split fingerprint (sha256[:16] of ordered relative paths): %s" % split_fingerprint(split))
    lines.append("")
    hdr = "%-22s %8s %8s %8s %8s" % ("class", "train", "val", "test", "total")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for ci, cname in enumerate(classes):
        tr = int((y[split["train_idx"]] == ci).sum())
        va = int((y[split["val_idx"]] == ci).sum())
        te = int((y[split["test_idx"]] == ci).sum())
        lines.append("%-22s %8d %8d %8d %8d" % (cname, tr, va, te, tr + va + te))
    lines.append("-" * len(hdr))
    lines.append("%-22s %8d %8d %8d %8d" % (
        "TOTAL", len(split["train_idx"]), len(split["val_idx"]),
        len(split["test_idx"]), len(split["samples"])))
    return "\n".join(lines)


def dump_split_indices(split, path_json, path_txt=None):
    """Persist the exact split so every experiment can be shown to share it."""
    root = split["root"]

    def rels(key):
        return [os.path.relpath(split["samples"][int(i)][0], root).replace("\\", "/")
                for i in split[key]]

    payload = {
        "root": root,
        "classes": split["classes"],
        "protocol": {
            "library": "sklearn.model_selection.train_test_split",
            "stratified": True,
            "random_state": SPLIT_SEED,
            "step1_test_size": TEST_SIZE_1,
            "step2_test_size": TEST_SIZE_2,
        },
        "counts": {
            "total": len(split["samples"]),
            "train": len(split["train_idx"]),
            "val": len(split["val_idx"]),
            "test": len(split["test_idx"]),
        },
        "fingerprint": split_fingerprint(split),
        "train_idx": [int(i) for i in split["train_idx"]],
        "val_idx": [int(i) for i in split["val_idx"]],
        "test_idx": [int(i) for i in split["test_idx"]],
        "train_files": rels("train_idx"),
        "val_files": rels("val_idx"),
        "test_files": rels("test_idx"),
    }
    ajson(path_json, payload)
    if path_txt:
        awrite(path_txt, split_report(split) + "\n")
    return payload


# Torch dataset + transforms
class PVDataset(Dataset):
    def __init__(self, samples, indices, transform):
        self.samples = samples
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        path, label = self.samples[int(self.indices[i])]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def train_transform(size=224):
    """Resize(256), RandomCrop(224), H-flip, V-flip, ColorJitter(0.2,0.2,0.2)."""
    resize = int(round(size * 256.0 / 224.0))
    return transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size=224):
    """Resize(224) only, per protocol (no center crop)."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def class_weights(split, device=None):
    """w_c = N_total / (N_classes * N_c), computed on the training split."""
    y_tr = split["y"][split["train_idx"]]
    n_classes = len(split["classes"])
    counts = np.array([(y_tr == c).sum() for c in range(n_classes)], dtype=np.float64)
    w = y_tr.shape[0] / (n_classes * np.maximum(counts, 1.0))
    t = torch.tensor(w, dtype=torch.float32)
    return t.to(device) if device is not None else t


# Models
# Registry for models that do not come from timm (e.g. VMamba, which lives in
# an external repo). baselines.py registers its builder here so
# the rest of the training machinery needs no special-casing.
EXTRA_BUILDERS = {}


def register_builder(key, fn):
    """fn(num_classes, pretrained) -> nn.Module"""
    EXTRA_BUILDERS[key] = fn


def build_model(key, num_classes=6, pretrained=True, img_size=None):
    """Create a model by project key. Checks EXTRA_BUILDERS first, then timm."""
    if key in EXTRA_BUILDERS:
        return EXTRA_BUILDERS[key](num_classes=num_classes, pretrained=pretrained)
    import timm
    if key not in MODEL_ZOO:
        raise KeyError("unknown model key: %s" % key)
    name = MODEL_ZOO[key][0]
    kwargs = {"pretrained": pretrained, "num_classes": num_classes}
    if img_size is not None:
        kwargs["img_size"] = img_size
    return timm.create_model(name, **kwargs)


def checkpoint_path(key, ckpt_dir):
    fn = MODEL_ZOO[key][1]
    return None if fn is None else os.path.join(ckpt_dir, fn)



def local_path(p):
    """Recorded paths come from the machine the experiments ran on. Use the path
    as recorded if it exists; otherwise look for the same file under the current
    user's home folder (where restore.py and the README put checkpoints and data)."""
    if os.path.exists(p):
        return p
    for old in ("/home/vmamba/", "/mnt/d/resu/"):
        if p.startswith(old):
            return os.path.join(os.path.expanduser("~"), p[len(old):])
    return p


def load_checkpoint_into(model, path, device="cpu"):
    """Load a saved .pth into model. Tolerates raw state_dict, or a dict with
    'state_dict'/'model'/'model_state_dict' keys, and strips 'module.' prefixes.
    Returns (missing, unexpected)."""
    obj = torch.load(path, map_location=device, weights_only=False)
    sd = obj
    if isinstance(obj, dict):
        for k in ("state_dict", "model_state_dict", "model", "net"):
            if k in obj and isinstance(obj[k], dict):
                sd = obj[k]
                break
    if not isinstance(sd, dict):
        raise ValueError("could not find a state_dict inside %s" % path)
    clean = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        nk = k[7:] if k.startswith("module.") else k
        clean[nk] = v
    missing, unexpected = model.load_state_dict(clean, strict=False)
    return list(missing), list(unexpected)


def count_params_m(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


# Environment reporting (goes into the paper's reproducibility table)
def env_info():
    import platform
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": str(torch.backends.cudnn.version()),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except Exception:
        info["torchvision"] = "n/a"
    try:
        import timm
        info["timm"] = timm.__version__
    except Exception:
        info["timm"] = "n/a"
    try:
        import sklearn
        info["sklearn"] = sklearn.__version__
    except Exception:
        info["sklearn"] = "n/a"
    try:
        info["numpy"] = np.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        p = torch.cuda.get_device_properties(0)
        info["gpu_mem_gb"] = round(p.total_memory / 1024 ** 3, 2)
        info["gpu_capability"] = "%d.%d" % (p.major, p.minor)
    else:
        info["gpu"] = "none"
    return info


def env_report(info=None):
    info = info or env_info()
    lines = ["Reproducibility / environment", "-" * 40]
    order = ["python", "torch", "torchvision", "timm", "sklearn", "numpy",
             "torch_cuda", "cudnn", "cuda_available", "gpu", "gpu_mem_gb",
             "gpu_capability", "platform"]
    for k in order:
        if k in info:
            lines.append("%-16s : %s" % (k, info[k]))
    return "\n".join(lines)


def fmt_hms(seconds):
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return "%dh %02dm %02ds" % (h, m, s)


class Timer(object):
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self):
        return time.time() - self.t0
