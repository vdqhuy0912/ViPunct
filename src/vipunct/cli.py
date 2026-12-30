import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .data import split_data
from .runtime import benchmark, export, ort_runner, predict


def positive(s):
    n = int(s)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "predict", "export", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("--out", default="artifacts/demo")
        p.add_argument("--threads", type=positive, default=2)
        if name in ("train", "evaluate"):
            p.add_argument("--data", default="data/sample.jsonl")
        if name in ("predict", "evaluate", "benchmark"):
            p.add_argument(
                "--backend",
                choices=["torch", "fp32", "int8"],
                default="int8" if name == "benchmark" else "torch",
            )
        if name in ("train", "evaluate"):
            p.add_argument("--batch-size", type=positive, default=16)
        if name == "train":
            p.add_argument(
                "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
            )
            p.add_argument(
                "--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto"
            )
            p.add_argument("--num-workers", type=int, default=0)
            p.add_argument(
                "--patience", type=int, default=5, help="0 disables early stopping"
            )
            p.add_argument(
                "--resume", action="store_true", help="Resume from last.pt in --out"
            )
            p.add_argument("--no-tensorboard", action="store_true")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--config", default="configs/small.yaml")
            p.add_argument("--epochs", type=positive, default=30)
            p.add_argument(
                "--log-every",
                type=positive,
                default=50,
                help="Print training progress every N batches",
            )
        if name == "predict":
            p.add_argument("text")
        if name == "evaluate":
            p.add_argument("--split", choices=["train", "dev", "test"], default="dev")
            p.add_argument(
                "--errors-jsonl",
                type=Path,
                help="Create a JSONL file with every incorrect gap prediction",
            )
        if name == "benchmark":
            p.add_argument("--runs", type=positive, default=1000)
            p.add_argument("--warmup", type=positive, default=100)
            p.add_argument(
                "--lengths",
                nargs="+",
                type=positive,
                default=[32, 64, 128, 256, 512, 1024],
            )
    args = parser.parse_args()
    if args.command == "train" and min(args.num_workers, args.patience) < 0:
        parser.error("num-workers and patience must be nonnegative")
    if args.command == "evaluate":
        print(
            f"Evaluating {args.split} with {args.backend} | checkpoint {args.out}",
            file=sys.stderr,
            flush=True,
        )
    if getattr(args, "backend", "torch") == "torch" or args.command == "evaluate":
        import torch

        torch.set_num_threads(args.threads)
        from .train import evaluate, load_model, runner, train
    if args.command == "train":
        return train(args)
    path = Path(args.out)
    meta = json.loads((path / "meta.json").read_text())
    if args.command == "export":
        return export(path, meta, args.threads)
    if args.backend == "torch":
        run = runner(load_model(path, meta))
    else:
        run = ort_runner(
            path / ("model.onnx" if args.backend == "fp32" else "model.int8.onnx"),
            args.threads,
        )
    if args.command == "predict":
        print(predict(args.text, meta, run))
        return
    if args.command == "benchmark":
        result = benchmark(meta, run, args)
    else:
        print(f"Loading {args.data} ...", file=sys.stderr, flush=True)
        ids, data = split_data(args.data, meta["seed"])
        if ids != meta["splits"]:
            parser.error("Document split differs from training")
        error_output = (
            args.errors_jsonl.open("x", encoding="utf8")
            if args.errors_jsonl
            else nullcontext()
        )
        with error_output as errors:
            result = evaluate(
                data[args.split],
                meta,
                run,
                progress=True,
                split=args.split,
                batch_size=args.batch_size,
                errors=errors,
            )
    print(json.dumps(result, indent=2))
