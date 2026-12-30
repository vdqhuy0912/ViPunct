from time import perf_counter_ns

import numpy as np

from .text import render, tokenize, windows


def predict(text, meta, run):
    row = tokenize(text)
    cfg = meta["config"]
    ids = [meta["vocab"].get(t.key, 1) for t in row]
    marks = [max(t.label, 0) for t in row]
    labels = []
    for a, b, l, r in windows(len(row), cfg["max_length"], cfg["overlap"]):
        labels.extend(run(ids[a:b], marks[a:b])[l - a : r - a])
    return render(text, row, labels)


def session(file, threads):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(file), opts, providers=["CPUExecutionProvider"])


def ort_runner(file, threads):
    engine = session(file, threads)
    inputs = {i.name for i in engine.get_inputs()}

    def run(ids, marks, *, batched=False):
        feed = {
            k: np.asarray(v if batched else [v], dtype=np.int64)
            for k, v in (("ids", ids), ("marks", marks))
            if k in inputs
        }
        output = engine.run(None, feed)[0].argmax(-1)
        return output if batched else output[0].tolist()

    return run


def export(path, meta, threads):
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    from .train import load_model

    model = load_model(path, meta)
    output = path / "model.onnx"
    example = torch.ones((1, 8), dtype=torch.long)
    torch.onnx.export(
        model,
        (example, example),
        str(output),
        opset_version=17,
        dynamo=False,
        input_names=["ids", "marks"],
        output_names=["logits"],
        dynamic_axes={k: {0: "batch", 1: "length"} for k in ["ids", "marks", "logits"]},
    )
    engine = session(output, threads)
    for n in [1, 17, meta["config"]["max_length"]]:
        ids = torch.arange(n).view(1, n) % (meta["config"]["vocab_size"] - 1) + 1
        feed = {"ids": ids.numpy(), "marks": (ids % 3).numpy()}
        actual = engine.run(None, {i.name: feed[i.name] for i in engine.get_inputs()})[
            0
        ]
        expected = model(ids, ids % 3).detach().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    quantize_dynamic(
        str(output),
        str(path / "model.int8.onnx"),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )
    print("FP32 parity OK, exported FP32 and dynamic INT8")


def benchmark(meta, run, args):
    import onnxruntime as ort

    return measure_latency(
        lambda text: predict(text, meta, run), args, ort.__version__, args.backend
    )


def benchmark_text(n):
    return " ".join((["hôm", "nay", "trời", "đẹp", "tôi", "đi", "bộ", "về"] * n)[:n])


def measure_latency(predict_text, args, runtime, backend):
    import resource
    import sys
    from platform import machine

    result = {
        "arch": machine(),
        "runtime": runtime,
        "threads": args.threads,
        "backend": backend,
        "runs": args.runs,
        "warmup": args.warmup,
        "latency_ms": {},
    }
    for n in args.lengths:
        text = benchmark_text(n)
        print(
            f"CPU | length {n} | {args.warmup} warmup + {args.runs} runs",
            file=sys.stderr,
            flush=True,
        )
        times = []
        for i in range(args.warmup + args.runs):
            start = perf_counter_ns()
            predict_text(text)
            if i >= args.warmup:
                times.append((perf_counter_ns() - start) / 1e6)
        result["latency_ms"][n] = dict(
            zip(["p50", "p95", "p99"], np.percentile(times, [50, 95, 99]).tolist())
        )
        print(
            f"length {n} | p99 {result['latency_ms'][n]['p99']:.2f} ms",
            file=sys.stderr,
            flush=True,
        )
    result["peak_rss_native_units"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result
