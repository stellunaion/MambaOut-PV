"""Export MambaOut-Small and Swin-S to TensorFlow Lite with ai-edge-torch.

ai-edge-torch converts PyTorch to TFLite directly through torch.export. We tried
onnx2tf first, but it produced no output after 110 minutes on the MambaOut-Small
graph, so that route was dropped.

For each model the script writes a float32 and an INT8 TFLite file. INT8 uses
post-training quantisation calibrated on training images only, and both files
are evaluated on the held-out test images, so the cost of quantisation is
measured. A model that fails to convert is logged and the script moves on.

Run it in the separate `tflite` conda environment so that the ai-edge-torch
dependencies do not change the main `pv` environment.
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, PVDataset, aprint, ajson, awrite, build_model, checkpoint_path,
    eval_transform, fmt_hms, load_checkpoint_into, make_split, set_seed,
    split_fingerprint,
)

MODELS = ["mambaout_small", "swin_small"]


def mb(p):
    try:
        return os.path.getsize(p) / 1024.0 ** 2
    except Exception:
        return None


def tflite_accuracy(path, ds):
    """Run a .tflite over the test split on CPU."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        from tensorflow.lite.python.interpreter import Interpreter
    interp = Interpreter(model_path=path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outd = interp.get_output_details()[0]
    dt = inp["dtype"]
    # ai-edge-torch keeps PyTorch NCHW ordering
    shape = list(inp["shape"])
    nchw = len(shape) == 4 and shape[1] == 3
    P, G = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        a = x.numpy()[None, ...].astype(np.float32)
        if not nchw:
            a = a.transpose(0, 2, 3, 1)
        if dt in (np.int8, np.uint8):
            s, z = inp["quantization"]
            s = s or 1.0
            a = np.clip(np.round(a / s + z), np.iinfo(dt).min,
                        np.iinfo(dt).max).astype(dt)
        interp.set_tensor(inp["index"], a)
        interp.invoke()
        o = interp.get_tensor(outd["index"])
        if o.dtype in (np.int8, np.uint8):
            s, z = outd["quantization"]
            o = (o.astype(np.float32) - z) * (s or 1.0)
        P.append(int(np.argmax(o, axis=1)[0]))
        G.append(int(y))
    P, G = np.array(P), np.array(G)
    return float((P == G).mean() * 100.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--ckpt-dir", default=os.path.expanduser("~"))
    ap.add_argument("--out-dir", default=os.path.join(RESULTS, "ondevice"))
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--calib", type=int, default=64)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    test_ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    train_ds = PVDataset(split["samples"], split["train_idx"], eval_transform(224))

    rng = np.random.RandomState(42)
    cidx = rng.choice(len(split["train_idx"]),
                      size=min(args.calib, len(split["train_idx"])), replace=False)

    L = []

    def log(s):
        aprint(s)
        L.append(s)

    log("=" * 78)
    log("TFLITE EXPORT via ai-edge-torch")
    log("=" * 78)
    log("torch %s | python %d.%d" % (torch.__version__, sys.version_info[0],
                                     sys.version_info[1]))
    # ai-edge-torch was renamed to litert-torch; the old shim is now empty, so
    # prefer the new module and fall back only for older installs.
    ai_edge_torch = None
    try:
        import litert_torch as ai_edge_torch
        log("litert_torch %s (ai-edge-torch successor)"
            % getattr(ai_edge_torch, "version", "?"))
    except Exception:
        try:
            import ai_edge_torch
            if not hasattr(ai_edge_torch, "convert"):
                raise ImportError("ai_edge_torch shim has no convert()")
            log("ai_edge_torch %s" % getattr(ai_edge_torch, "__version__", "?"))
        except Exception as e:
            log("FATAL: no working converter: %s" % str(e)[:150])
            return 1
    log("split fingerprint : %s" % fp)
    log("test images       : %d" % len(split["test_idx"]))
    log("INT8 calibration  : %d images from the TRAIN split only" % len(cidx))
    log("ESTIMATED WALL-CLOCK: about 0h 25m")
    log("")
    log("NOTE: onnx2tf was tried first and produced no output after 110 minutes")
    log("on MambaOut-Small, never emitting even a SavedModel. That toolchain was")
    log("abandoned as unreliable. This is recorded because which export paths")
    log("actually work is itself a deployability finding.")
    log("")

    t0 = time.time()
    results = {}
    for key in args.models:
        log("-" * 78)
        log("MODEL: %s" % key)
        log("-" * 78)
        r = {"model": key}
        try:
            model = build_model(key, num_classes=6, pretrained=False)
            cp = checkpoint_path(key, args.ckpt_dir)
            if cp and os.path.isfile(cp):
                load_checkpoint_into(model, cp, device="cpu")
                r["checkpoint"] = os.path.basename(cp)
            model.eval()

            sample = (torch.randn(1, 3, 224, 224),)

            # float32
            f32_path = os.path.join(args.out_dir, "%s_f32.tflite" % key)
            try:
                log("    converting float32 ...")
                edge = ai_edge_torch.convert(model, sample)
                edge.export(f32_path)
                r["f32"] = {"ok": True, "size_mb": mb(f32_path)}
                log("    TFLite float32 : OK, %.1f MB" % r["f32"]["size_mb"])
                r["f32"]["acc"] = tflite_accuracy(f32_path, test_ds)
                log("    float32 accuracy: %.2f%%" % r["f32"]["acc"])
            except Exception as e:
                r["f32"] = {"ok": False,
                            "error": "%s: %s" % (type(e).__name__, str(e)[:400])}
                log("    TFLite float32 FAILED: %s" % str(e)[:220])

            # INT8
            int8_path = os.path.join(args.out_dir, "%s_int8.tflite" % key)
            try:
                log("    converting INT8 (post-training quantisation) ...")
                try:
                    from litert_torch.quantize import pt2e_quantizer, quant_config
                except Exception:
                    from ai_edge_torch.quantize import pt2e_quantizer, quant_config
                # PT2E moved out of torch.ao into torchao around torch 2.12
                try:
                    from torch.ao.quantization.quantize_pt2e import (
                        convert_pt2e, prepare_pt2e)
                except Exception:
                    from torchao.quantization.pt2e.quantize_pt2e import (
                        convert_pt2e, prepare_pt2e)

                quantizer = pt2e_quantizer.PT2EQuantizer().set_global(
                    pt2e_quantizer.get_symmetric_quantization_config(
                        is_per_channel=True))
                # export_for_training was removed around torch 2.12; plain
                # torch.export.export(...).module() is the replacement
                if hasattr(torch.export, "export_for_training"):
                    exported = torch.export.export_for_training(model, sample).module()
                else:
                    exported = torch.export.export(model, sample).module()
                prepared = prepare_pt2e(exported, quantizer)
                # calibrate on training images only
                with torch.no_grad():
                    for i in cidx:
                        prepared(train_ds[int(i)][0].unsqueeze(0))
                converted = convert_pt2e(prepared, fold_quantize=False)
                qcfg = quant_config.QuantConfig(pt2e_quantizer=quantizer)
                edge_q = ai_edge_torch.convert(converted, sample,
                                               quant_config=qcfg)
                edge_q.export(int8_path)
                r["int8"] = {"ok": True, "size_mb": mb(int8_path)}
                log("    TFLite INT8    : OK, %.1f MB" % r["int8"]["size_mb"])
                r["int8"]["acc"] = tflite_accuracy(int8_path, test_ds)
                log("    INT8 accuracy   : %.2f%%" % r["int8"]["acc"])
                if r.get("f32", {}).get("acc") is not None:
                    d = r["int8"]["acc"] - r["f32"]["acc"]
                    r["int8"]["delta_vs_f32"] = d
                    log("    quantisation cost: %+.2f accuracy points" % d)
                if r.get("f32", {}).get("size_mb"):
                    r["int8"]["compression"] = r["f32"]["size_mb"] / r["int8"]["size_mb"]
                    log("    size reduction  : %.2fx" % r["int8"]["compression"])
            except Exception as e:
                r["int8"] = {"ok": False,
                             "error": "%s: %s" % (type(e).__name__, str(e)[:400])}
                log("    TFLite INT8 FAILED: %s" % str(e)[:220])

            del model
        except Exception as e:
            r["fatal"] = str(e)[:300]
            log("    FATAL: %s" % str(e)[:200])
            log(traceback.format_exc()[-400:])
        results[key] = r
        log("")

    log("=" * 78)
    log("SUMMARY")
    log("=" * 78)
    h = "%-16s %14s %10s %14s %10s %12s" % ("model", "f32 size", "f32 acc",
                                            "int8 size", "int8 acc", "quant cost")
    log(h)
    log("-" * len(h))
    for k in args.models:
        r = results.get(k, {})
        f = r.get("f32", {})
        q = r.get("int8", {})
        log("%-16s %14s %10s %14s %10s %12s" % (
            k,
            ("%.1f MB" % f["size_mb"]) if f.get("size_mb") else "FAIL",
            ("%.2f%%" % f["acc"]) if f.get("acc") is not None else "-",
            ("%.1f MB" % q["size_mb"]) if q.get("size_mb") else "FAIL",
            ("%.2f%%" % q["acc"]) if q.get("acc") is not None else "-",
            ("%+.2f pts" % q["delta_vs_f32"]) if q.get("delta_vs_f32") is not None else "-"))
    log("-" * len(h))
    log("")
    log("Accuracy here is measured with the TFLite interpreter on an x86 CPU.")
    log("That is the correct way to measure quantisation-induced accuracy loss,")
    log("which is hardware-independent. It is NOT a phone measurement and no")
    log("latency number appears in this file. For device latency, thermal")
    log("behaviour and battery, follow ondevice_protocol.md.")
    log("elapsed: %s" % fmt_hms(time.time() - t0))

    ajson(os.path.join(args.out_dir, "export_tflite.json"),
          {"split_fingerprint": fp, "torch": torch.__version__,
           "calibration_images": int(len(cidx)), "results": results})
    awrite(os.path.join(args.out_dir, "export_tflite.txt"), "\n".join(L) + "\n")
    aprint("wrote results/ondevice/export_tflite.{txt,json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
