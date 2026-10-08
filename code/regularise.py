"""Turn the raw SAM panel masks into the reference panel region.

SAM segments the visible panel surface, so anything lying on a panel (bird
droppings, snow, burn marks, impact craters) can be cut out of the mask as a
hole or a notch. For a fault classifier that material is the evidence, so it has
to count as panel. The same rule is applied to every image, whatever its label:
specks smaller than 0.5 percent of the image are removed, enclosed holes are
filled, and each remaining component is replaced by its convex hull. The result
is the convex outline of each detected panel array.

The raw masks are kept in masks/raw/. Images whose raw mask covers less than 5
percent of the frame are listed for review, since the panel was probably missed.
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "masks")
RAW, REG = os.path.join(D, "raw"), D


def regularise(m):
    m = m.astype(bool)
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    keep = np.zeros_like(m)
    for k, s in enumerate(sizes, start=1):
        if s >= 0.005 * m.size:
            keep |= lab == k
    keep = ndimage.binary_fill_holes(keep)
    out = np.zeros(m.shape, np.uint8)
    lab, n = ndimage.label(keep)
    for k in range(1, n + 1):
        pts = np.argwhere(lab == k)[:, ::-1].astype(np.int32)      # (x, y)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(out, hull, 1)
    return out.astype(bool)


def main():
    os.makedirs(RAW, exist_ok=True)
    stats = {}
    for f in sorted(os.listdir(REG)):
        if not f.endswith(".png"):
            continue
        raw_p, reg_p = os.path.join(RAW, f), os.path.join(REG, f)
        if not os.path.isfile(raw_p):
            shutil.copy2(reg_p, raw_p)                 # first run: archive the raw mask
        m = np.array(Image.open(raw_p)) > 127
        r = regularise(m)
        Image.fromarray(r.astype(np.uint8) * 255).save(reg_p)
        stats[f] = {"raw_area": float(m.mean()), "reg_area": float(r.mean()),
                    "added": float((r & ~m).mean())}
    small = sorted([k for k, v in stats.items() if v["raw_area"] < 0.05])
    json.dump({"rule": "speck removal (<0.5%), hole filling, per-component convex hull",
               "masks": stats, "panel_not_found": small},
              open(os.path.join(D, "regularisation.json"), "w"), indent=1)
    a = np.array([v["added"] for v in stats.values()])
    print("regularised %d masks; median added area %.3f, 90th pct %.3f; raw area < 5%%: %s"
          % (len(stats), np.median(a), np.percentile(a, 90), small))


if __name__ == "__main__":
    main()
