"""Find where and why the Core ML conversion of Swin-S fails.

Runs the same conversion path as ondevice.py (torch.jit.trace, then
coremltools.convert to an ML program) for Swin-S and MambaOut-Small on the CPU.
For each model it records whether conversion succeeds, the full traceback if it
does not, and the versions of PyTorch, NumPy and coremltools. Running it in
several environments shows whether a failure comes from the architecture or
from the converter.
"""
import json
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def versions():
    v = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__}
    for m in ("coremltools", "timm", "onnx", "onnxruntime"):
        try:
            v[m] = __import__(m).__version__
        except Exception:
            v[m] = "n/a"
    return v


def main():
    import coremltools as ct
    import timm
    out = {"versions": versions(), "models": {}}
    print(json.dumps(out["versions"]))
    for key in ("swin_small_patch4_window7_224.ms_in1k", "mambaout_small.in1k"):
        model = timm.create_model(key, pretrained=False, num_classes=6).eval()
        ex = torch.randn(1, 3, 224, 224)
        traced = torch.jit.trace(model, ex, strict=False)
        rec = {}
        try:
            ct.convert(traced, inputs=[ct.TensorType(name="input", shape=ex.shape)],
                       convert_to="mlprogram")
            rec["ok"] = True
        except Exception as e:
            tb = traceback.format_exc()
            rec["ok"] = False
            rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            frames = [l.strip() for l in tb.splitlines() if l.strip().startswith("File")]
            rec["innermost_frames"] = frames[-6:]
            # coremltools logs the torch op it was converting; capture its name
            rec["traceback_tail"] = tb.splitlines()[-25:]
        out["models"][key] = rec
        print(key, "OK" if rec["ok"] else rec["error"])
        if not rec["ok"]:
            print("\n".join(rec["traceback_tail"]))
    tag = os.environ.get("TAG", "env")
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "ondevice")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "coreml%s.json" % tag), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
