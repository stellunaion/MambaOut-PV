"""Pixel masks of the PV panel area for the corpus images.

The masks replace a fixed central box (60 percent of each side) as the stand-in
for the panel. Grounding DINO, prompted with "solar
panel.", proposes panel boxes, SAM turns each box into a mask, and the union of
the masks is the panel region. Masks are saved at the 224 x 224 model input
size, which lines up pixel for pixel with the input because evaluation uses a
plain resize. The raw boxes are saved in original image coordinates.

Every mask is then checked on contact sheets, and regularise.py applies
one clean-up rule to all of them.

Usage:
  python segment.py --subset test   # the 131 held-out images
  python segment.py --subset all    # all 869 images
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MASKS, aprint, ajson, make_split, split_fingerprint  # noqa: E402

GDINO = "IDEA-Research/grounding-dino-base"
SAM = "facebook/sam-vit-base"
PROMPT = "solar panel. photovoltaic panel."
BOX_THR = 0.30
TEXT_THR = 0.25
OUT = MASKS
SIZE = 224


def load_models(device):
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                              SamModel, SamProcessor)
    gp = AutoProcessor.from_pretrained(GDINO)
    # panels are large objects: a smaller detection input keeps the detector
    # inside a small GPU memory budget without affecting the boxes found
    try:
        gp.image_processor.size = {"shortest_edge": 512, "longest_edge": 853}
    except Exception:
        pass
    gm = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO).to(device).eval()
    sp = SamProcessor.from_pretrained(SAM)
    sm = SamModel.from_pretrained(SAM).to(device).eval()
    return gp, gm, sp, sm


@torch.no_grad()
def segment(img, gp, gm, sp, sm, device):
    if device == "cuda":
        with torch.autocast("cuda", dtype=torch.float16):
            return _segment(img, gp, gm, sp, sm, device)
    return _segment(img, gp, gm, sp, sm, device)


def _segment(img, gp, gm, sp, sm, device):
    W, H = img.size
    inp = gp(images=img, text=PROMPT, return_tensors="pt").to(device)
    out = gm(**inp)
    det = gp.post_process_grounded_object_detection(
        out, inp.input_ids, threshold=BOX_THR, text_threshold=TEXT_THR,
        target_sizes=[(H, W)])[0]
    boxes = det["boxes"].cpu().numpy().tolist()
    scores = det["scores"].cpu().numpy().tolist()
    # drop boxes that cover essentially the whole frame only if smaller boxes exist
    if not boxes:
        return np.zeros((H, W), bool), [], []
    si = sp(img, input_boxes=[boxes], return_tensors="pt").to(device)
    so = sm(**si, multimask_output=False)
    masks = sp.image_processor.post_process_masks(
        so.pred_masks.cpu(), si["original_sizes"].cpu(), si["reshaped_input_sizes"].cpu())[0]
    m = masks[:, 0].numpy().astype(bool).any(0)
    return m, boxes, scores


def contact_sheet(items, path, cols=6, tile=220):
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 16)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for i, (img, mask, label) in enumerate(items):
        t = img.resize((tile, tile))
        a = np.array(t).astype(np.float32)
        mm = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((tile, tile))) > 127
        a[~mm] = a[~mm] * 0.35                      # darken background
        edge = mm ^ np.roll(mm, 1, 0) | mm ^ np.roll(mm, 1, 1)
        a[edge] = [255, 0, 0]
        x, y = (i % cols) * tile, (i // cols) * (tile + 16)
        sheet.paste(Image.fromarray(a.clip(0, 255).astype(np.uint8)), (x, y + 16))
        d.text((x + 2, y + 2), label[:34], fill=(0, 0, 0))
    sheet.save(path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--subset", default="test", choices=["test", "all"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--mem-gb", type=float, default=2.0)
    args = ap.parse_args()

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    idx = split["test_idx"] if args.subset == "test" else np.arange(len(split["samples"]))
    os.makedirs(os.path.join(OUT, "qc"), exist_ok=True)
    meta_path = os.path.join(OUT, "meta.json")
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {}

    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        # share the GPU with a running training job without starving it
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb * 1024 ** 3
                                                       / torch.cuda.get_device_properties(0).total_memory))
    gp, gm, sp, sm = load_models(args.device)
    aprint("models loaded: %s + %s" % (GDINO, SAM))
    qc = {}
    for n, i in enumerate(idx):
        path, y = split["samples"][int(i)]
        rel = os.path.relpath(path, split["root"]).replace("\\", "/")
        key = rel.replace("/", "__")
        mpath = os.path.join(OUT, os.path.splitext(key)[0] + ".png")
        img = Image.open(path).convert("RGB")
        img_full_size = img.size
        if max(img.size) > 1024:                 # SAM works at 1024 internally
            img.thumbnail((1024, 1024), Image.BILINEAR)
        if rel in meta and os.path.isfile(mpath):
            m224 = np.array(Image.open(mpath)) > 127
        else:
            try:
                m, boxes, scores = segment(img, gp, gm, sp, sm, args.device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                aprint("OOM on %s, retrying on cpu" % rel)
                gm.cpu(); sm.cpu()
                m, boxes, scores = segment(img, gp, gm, sp, sm, "cpu")
                gm.to(args.device); sm.to(args.device)
            m224 = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.NEAREST)) > 127
            Image.fromarray(m224.astype(np.uint8) * 255).save(mpath)
            meta[rel] = {"idx": int(i), "label": int(y), "class": split["classes"][y],
                         "size": list(img_full_size), "seg_size": list(img.size),
                         "boxes": boxes, "scores": scores,
                         "area_frac": float(m224.mean()), "n_boxes": len(boxes)}
        qc.setdefault(split["classes"][y], []).append(
            (img, m224, "%d %s %.2f" % (int(i), os.path.basename(rel), m224.mean())))
        if (n + 1) % 10 == 0:
            aprint("  %d / %d" % (n + 1, len(idx)))
            ajson(meta_path, meta)
    ajson(meta_path, meta)
    if args.subset == "test":
        for cname, items in qc.items():
            for k in range(0, len(items), 24):
                contact_sheet(items[k:k + 24], os.path.join(OUT, "qc", "%s_%02d.jpg" % (cname, k // 24)))
    areas = [v["area_frac"] for v in meta.values()]
    aprint("done: %d masks, split %s, median panel area %.2f, empty %d"
           % (len(meta), fp, float(np.median(areas)), sum(a == 0 for a in areas)))


if __name__ == "__main__":
    main()
