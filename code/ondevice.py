"""Export MambaOut-Small and Swin-S for mobile runtimes and check each stage.

For each model the script exports to ONNX (opset 17) and checks accuracy with
ONNX Runtime on the CPU, then converts to Core ML (an .mlpackage) and records
which operators fail. It also tries TensorFlow Lite through onnx2tf; the TFLite
results in the paper come from tfliteexport.py instead.

Core ML models can be converted on Linux but not run, because the Core ML
runtime only exists on macOS, so this script reports conversion success and
file size only. Nothing here is measured on a phone, and none of these numbers
should be presented as on-device results.
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    RESULTS, PVDataset, aprint, ajson, awrite, build_model, checkpoint_path, env_info,
    env_report, eval_transform, fmt_hms, load_checkpoint_into, make_split,
    set_seed, split_fingerprint,
)

OPSET = 17
MODELS = ["mambaout_small", "swin_small"]


def mb(path):
    try:
        if os.path.isdir(path):
            tot = 0
            for r, _, fs in os.walk(path):
                for f in fs:
                    tot += os.path.getsize(os.path.join(r, f))
            return tot / 1024.0 ** 2
        return os.path.getsize(path) / 1024.0 ** 2
    except Exception:
        return None


def torch_accuracy(model, loader, device):
    model.eval()
    P, G = [], []
    with torch.no_grad():
        for x, y in loader:
            P.append(model(x.to(device)).argmax(1).cpu().numpy())
            G.append(y.numpy())
    P, G = np.concatenate(P), np.concatenate(G)
    return float((P == G).mean() * 100.0)


def export_onnx(model, path, device):
    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        model, dummy, path, opset_version=OPSET,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding=True)
    import onnx
    onnx.checker.check_model(onnx.load(path))
    return path


def onnx_ops(path):
    import onnx
    m = onnx.load(path)
    ops = {}
    for n in m.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    return ops


def onnx_accuracy(path, ds):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    P, G = [], []
    for i in range(len(ds)):
        x, y = ds[i]
        out = sess.run(None, {iname: x.unsqueeze(0).numpy().astype(np.float32)})[0]
        P.append(int(np.argmax(out, axis=1)[0]))
        G.append(int(y))
    P, G = np.array(P), np.array(G)
    return float((P == G).mean() * 100.0)


def export_tflite(onnx_path, outdir, rep_data, log):
    """ONNX -> TF SavedModel -> TFLite float32 and INT8, via onnx2tf.

    Returns dict with paths and any failure reason. onnx2tf emits NHWC models;
    the representative dataset is therefore fed as NHWC.
    """
    res = {"float32": None, "int8": None, "error": None, "fallback_notes": []}
    try:
        import onnx2tf
    except Exception as e:
        res["error"] = "onnx2tf unavailable: %s" % str(e)[:120]
        return res

    try:
        os.makedirs(outdir, exist_ok=True)
        rep_npy = os.path.join(outdir, "rep.npy")
        np.save(rep_npy, rep_data)     # (N, 224, 224, 3) float32, NHWC
        onnx2tf.convert(
            input_onnx_file_path=onnx_path,
            output_folder_path=outdir,
            output_signaturedefs=True,
            output_integer_quantized_tflite=True,
            quant_type="per-tensor",
            custom_input_op_name_np_data_path=[["input", rep_npy, [[[[0.0]]]], [[[[1.0]]]]]],
            non_verbose=True,
        )
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
        log("      onnx2tf raised: %s" % str(e)[:200])
        return res

    for f in sorted(os.listdir(outdir)):
        p = os.path.join(outdir, f)
        if not f.endswith(".tflite"):
            continue
        if "integer_quant" in f or "int8" in f:
            if res["int8"] is None:
                res["int8"] = p
        elif "float32" in f and res["float32"] is None:
            res["float32"] = p
    return res


def tflite_accuracy(path, ds, log):
    """Run the TFLite model over the test split. Returns (acc, notes)."""
    notes = []
    try:
        try:
            from tensorflow.lite.python.interpreter import Interpreter
        except Exception:
            from tflite_runtime.interpreter import Interpreter  # noqa
        interp = Interpreter(model_path=path)
        interp.allocate_tensors()
        inp = interp.get_input_details()[0]
        outd = interp.get_output_details()[0]
        in_dtype = inp["dtype"]
        P, G = [], []
        for i in range(len(ds)):
            x, y = ds[i]
            a = x.numpy().transpose(1, 2, 0)[None, ...].astype(np.float32)  # NHWC
            if in_dtype == np.int8 or in_dtype == np.uint8:
                scale, zp = inp["quantization"]
                if scale == 0:
                    scale = 1.0
                a = np.clip(np.round(a / scale + zp), np.iinfo(in_dtype).min,
                            np.iinfo(in_dtype).max).astype(in_dtype)
            interp.set_tensor(inp["index"], a)
            interp.invoke()
            o = interp.get_tensor(outd["index"])
            if o.dtype in (np.int8, np.uint8):
                s, z = outd["quantization"]
                o = (o.astype(np.float32) - z) * (s if s else 1.0)
            P.append(int(np.argmax(o, axis=1)[0]))
            G.append(int(y))
        P, G = np.array(P), np.array(G)
        return float((P == G).mean() * 100.0), notes
    except Exception as e:
        notes.append("tflite inference failed: %s" % str(e)[:200])
        log("      tflite inference failed: %s" % str(e)[:150])
        return None, notes


def export_coreml(model, path, log):
    """Conversion only. Prediction is macOS-only."""
    try:
        import coremltools as ct
    except Exception as e:
        return {"ok": False, "error": "coremltools unavailable: %s" % str(e)[:100]}
    try:
        model.eval()
        ex = torch.rand(1, 3, 224, 224)
        traced = torch.jit.trace(model.cpu(), ex, strict=False)
        m = ct.convert(traced,
                       inputs=[ct.TensorType(name="input", shape=ex.shape)],
                       convert_to="mlprogram")
        m.save(path)
        return {"ok": True, "path": path, "size_mb": mb(path)}
    except Exception as e:
        log("      coreml failed: %s" % str(e)[:180])
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/pvdata/Faulty_solar_panel"))
    ap.add_argument("--ckpt-dir", default=os.path.expanduser("~"))
    ap.add_argument("--out-dir", default=os.path.join(RESULTS, "ondevice"))
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--rep-size", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    split = make_split(args.data, verbose=False)
    fp = split_fingerprint(split)
    test_ds = PVDataset(split["samples"], split["test_idx"], eval_transform(224))
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4)

    # representative dataset for INT8 calibration: training split only
    rng = np.random.RandomState(42)
    rep_idx = rng.choice(len(split["train_idx"]),
                         size=min(args.rep_size, len(split["train_idx"])),
                         replace=False)
    rep_ds = PVDataset(split["samples"], split["train_idx"], eval_transform(224))
    rep = np.stack([rep_ds[int(i)][0].numpy().transpose(1, 2, 0) for i in rep_idx])
    rep = rep.astype(np.float32)

    lines = []

    def log(s):
        aprint(s)
        lines.append(s)

    log("=" * 78)
    log("ON-DEVICE EXPORT AND QUANTISATION")
    log("=" * 78)
    log("split fingerprint: %s" % fp)
    log("test images      : %d" % len(split["test_idx"]))
    log("INT8 calibration : %d images, drawn from the TRAIN split only" % len(rep))
    log("ESTIMATED WALL-CLOCK: about 0h 20m (export and CPU inference only)")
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
            else:
                r["checkpoint"] = None
                log("    WARN: no checkpoint, using ImageNet-init weights;")
                log("          accuracy numbers below are not meaningful, but the")
                log("          export success/failure result still is.")
            model.to(device).eval()
            r["torch_acc"] = torch_accuracy(model, test_dl, device)
            log("    PyTorch accuracy      : %.2f%%" % r["torch_acc"])

            # ONNX
            onnx_path = os.path.join(args.out_dir, "%s_op%d.onnx" % (key, OPSET))
            try:
                export_onnx(model, onnx_path, device)
                r["onnx"] = {"ok": True, "path": onnx_path, "size_mb": mb(onnx_path)}
                ops = onnx_ops(onnx_path)
                r["onnx"]["n_ops"] = int(sum(ops.values()))
                r["onnx"]["op_types"] = ops
                log("    ONNX opset %d         : OK, %.1f MB, %d nodes, %d distinct ops"
                    % (OPSET, r["onnx"]["size_mb"], sum(ops.values()), len(ops)))
                r["onnx"]["acc"] = onnx_accuracy(onnx_path, test_ds)
                log("    ONNX runtime accuracy : %.2f%%" % r["onnx"]["acc"])
            except Exception as e:
                r["onnx"] = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
                log("    ONNX export FAILED    : %s" % str(e)[:160])

            # TFLite
            if r.get("onnx", {}).get("ok"):
                tfdir = os.path.join(args.out_dir, "%s_tf" % key)
                log("    converting to TFLite ...")
                t = export_tflite(onnx_path, tfdir, rep, log)
                r["tflite"] = {"float32_path": t["float32"], "int8_path": t["int8"],
                               "error": t["error"]}
                if t["float32"]:
                    r["tflite"]["float32_mb"] = mb(t["float32"])
                    log("    TFLite float32        : OK, %.1f MB" % r["tflite"]["float32_mb"])
                if t["int8"]:
                    r["tflite"]["int8_mb"] = mb(t["int8"])
                    log("    TFLite INT8           : OK, %.1f MB" % r["tflite"]["int8_mb"])
                    acc, notes = tflite_accuracy(t["int8"], test_ds, log)
                    r["tflite"]["int8_acc"] = acc
                    r["tflite"]["notes"] = notes
                    if acc is not None:
                        log("    TFLite INT8 accuracy  : %.2f%%  (delta vs PyTorch %+.2f)"
                            % (acc, acc - r["torch_acc"]))
                if t["error"]:
                    log("    TFLite conversion FAILED: %s" % t["error"][:200])

            # Core ML
            log("    converting to Core ML ...")
            cm_path = os.path.join(args.out_dir, "%s.mlpackage" % key)
            r["coreml"] = export_coreml(model, cm_path, log)
            if r["coreml"].get("ok"):
                log("    Core ML               : converted, %.1f MB (cannot be RUN on Linux)"
                    % r["coreml"]["size_mb"])
            else:
                log("    Core ML FAILED        : %s" % str(r["coreml"].get("error"))[:160])

            del model
            torch.cuda.empty_cache()
        except Exception as e:
            r["fatal"] = str(e)[:300]
            log("    FATAL: %s" % str(e)[:200])
            log(traceback.format_exc()[-400:])
            torch.cuda.empty_cache()
        results[key] = r
        log("")

    # comparison
    log("=" * 78)
    log("DEPLOYABILITY COMPARISON")
    log("=" * 78)
    h = "%-16s %10s %10s %12s %12s %10s" % ("model", "ONNX", "TFLite f32",
                                            "TFLite INT8", "INT8 acc", "Core ML")
    log(h)
    log("-" * len(h))
    for k in args.models:
        r = results.get(k, {})
        log("%-16s %10s %10s %12s %12s %10s" % (
            k,
            "OK" if r.get("onnx", {}).get("ok") else "FAIL",
            ("%.1fMB" % r["tflite"]["float32_mb"]) if r.get("tflite", {}).get("float32_mb") else "FAIL",
            ("%.1fMB" % r["tflite"]["int8_mb"]) if r.get("tflite", {}).get("int8_mb") else "FAIL",
            ("%.2f%%" % r["tflite"]["int8_acc"]) if r.get("tflite", {}).get("int8_acc") is not None else "-",
            "OK" if r.get("coreml", {}).get("ok") else "FAIL"))
    log("-" * len(h))
    log("")

    # operator diff, the practically decisive part
    if len(args.models) >= 2:
        a, b = args.models[0], args.models[1]
        oa = results.get(a, {}).get("onnx", {}).get("op_types") or {}
        ob = results.get(b, {}).get("onnx", {}).get("op_types") or {}
        if oa and ob:
            log("OPERATOR SETS")
            log("  %s: %d distinct op types, %d nodes" % (a, len(oa), sum(oa.values())))
            log("  %s: %d distinct op types, %d nodes" % (b, len(ob), sum(ob.values())))
            only_b = sorted(set(ob) - set(oa))
            only_a = sorted(set(oa) - set(ob))
            log("  ops only in %s: %s" % (b, ", ".join(only_b) or "none"))
            log("  ops only in %s: %s" % (a, ", ".join(only_a) or "none"))
            log("")
            log("  Watch for gather/scatter/roll-style ops in the windowed-attention")
            log("  model: they implement the shifted-window cyclic shift and are the")
            log("  usual cause of delegate rejection on mobile NPUs, which forces a")
            log("  CPU fallback.")
            log("")

    log("HOW TO READ THIS")
    log("  Core ML rows are CONVERSION results only. coremltools cannot run a")
    log("  prediction on Linux, so no Core ML accuracy or latency is reported.")
    log("  TFLite accuracy was measured with the TFLite interpreter on this x86")
    log("  workstation. That is the right way to measure quantisation-induced")
    log("  accuracy loss, which is hardware-independent, but it is NOT a phone")
    log("  measurement. No latency number in this file is an on-device number.")
    log("  For device latency, thermal behaviour and battery, follow")
    log("  results/ondevice/ondevice_protocol.md.")
    log("")
    log("elapsed: %s" % fmt_hms(time.time() - t0))

    ajson(os.path.join(args.out_dir, "profile_ondevice.json"),
          {"env": env_info(), "split_fingerprint": fp, "opset": OPSET,
           "rep_size": int(len(rep)), "results": results})
    awrite(os.path.join(args.out_dir, "profile_ondevice.txt"), "\n".join(lines) + "\n")
    aprint("wrote results/ondevice/profile_ondevice.{txt,json}")


if __name__ == "__main__":
    main()
