import json
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import MODES, dataset_sha256, samples, split_data, vocabulary
from .model import ViPunctSmall
from .text import IGNORE


def batch(rows):
    return tuple(
        pad_sequence(
            [torch.tensor(x) for x in col], batch_first=True, padding_value=pad
        )
        for col, pad in zip(zip(*rows), [0, 0, IGNORE])
    )


def metrics(gold, pred):
    out = {}
    for i, name in enumerate(["comma", "period"], 1):
        tp = sum(y == p == i for y, p in zip(gold, pred))
        g, p = gold.count(i), pred.count(i)
        out[name] = {
            "precision": tp / max(p, 1),
            "recall": tp / max(g, 1),
            "f1": 2 * tp / max(g + p, 1),
            "support": g,
        }
    out["macro_f1"] = (out["comma"]["f1"] + out["period"]["f1"]) / 2
    out["error_rate"] = sum(y != p for y, p in zip(gold, pred)) / max(len(gold), 1)
    return out


@torch.inference_mode()
def evaluate(
    rows, meta, run, *, progress=False, split="dev", batch_size=16, errors=None
):
    report = {}
    for index, mode in enumerate(MODES, 1):
        items = sorted(
            samples(
                rows,
                meta,
                random.Random(meta["seed"]),
                mode,
                with_context=errors is not None,
            ),
            key=lambda item: len(item[0]),
        )
        model_inputs = items if errors is None else [item[:3] for item in items]
        loader = DataLoader(model_inputs, batch_size=batch_size, collate_fn=batch)
        total = len(loader)
        prefix = f"{split} {index}/{len(MODES)} {mode}"
        interactive = progress and sys.stderr.isatty()
        if progress:
            print(f"{prefix} | {total} batches", file=sys.stderr, flush=True)
        gold, pred, base = [], [], []
        batches = tqdm(loader, desc=mode, leave=False, disable=not interactive)
        for step, (ids, marks, targets) in enumerate(batches, 1):
            labels = torch.as_tensor(run(ids, marks, batched=True))
            keep = targets != IGNORE
            gold.extend(targets[keep].tolist())
            pred.extend(labels[keep].tolist())
            base.extend(marks[keep].tolist())
            if errors is not None:
                for i, j in ((labels != targets) & keep).nonzero().tolist():
                    row_index, start, tokens = items[(step - 1) * batch_size + i][3]
                    expected = targets[i, j].item()
                    predicted = labels[i, j].item()
                    names = ("NONE", "COMMA", "PERIOD")
                    error = {
                        "split": split,
                        "mode": mode,
                        "row_index": row_index,
                        "token_index": start + j,
                        "token": tokens[j].key,
                        "left": " ".join(t.key for t in tokens[max(0, j - 8) : j]),
                        "right": " ".join(t.key for t in tokens[j + 1 : j + 9]),
                        "input": names[marks[i, j].item()],
                        "expected": names[expected],
                        "predicted": names[predicted],
                        "type": "missing"
                        if predicted == 0
                        else "extra"
                        if expected == 0
                        else "wrong_type",
                    }
                    errors.write(json.dumps(error, ensure_ascii=False) + "\n")
            if progress and not interactive and (step in (1, total) or step % 10 == 0):
                print(f"{prefix} | batch {step}/{total}", file=sys.stderr, flush=True)
        report[mode] = {"model": metrics(gold, pred), "unchanged": metrics(gold, base)}
    return report


def runner(model):
    model.eval()
    device = next(model.parameters()).device

    @torch.inference_mode()
    def predict(ids, marks, *, batched=False):
        if not batched:
            ids, marks = torch.tensor([ids]), torch.tensor([marks])
        output = model(ids.to(device), marks.to(device)).argmax(-1).cpu()
        return output if batched else output[0].tolist()

    return predict


def hardware(device, precision):
    available = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    if device == "auto":
        device = next(key for key in ("cuda", "mps", "cpu") if available[key])
    if not available[device]:
        raise ValueError(f"{device} unavailable in this PyTorch environment")
    if device != "cuda":
        if precision not in ("auto", "fp32"):
            raise ValueError("Mixed precision requires CUDA in this trainer")
        precision = "fp32"
    else:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        if precision == "auto":
            precision = "bf16" if bf16 else "fp16"
        if precision == "bf16" and not bf16:
            raise ValueError("GPU lacks native BF16 support; use --precision auto")
    return torch.device(device), precision


def schedule_factor(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    fraction = min(1, (step - warmup) / max(1, total - warmup))
    return (1 + math.cos(math.pi * fraction)) / 2


def train_loader(rows, meta, args, epoch, device):
    rng = random.Random(args.seed + epoch)
    items = list(samples(rows, meta, rng))
    # Random length buckets limit padding without fixing the batch order.
    rng.shuffle(items)
    size = args.batch_size
    chunks = []
    for i in range(0, len(items), size * 20):
        bucket = sorted(items[i : i + size * 20], key=lambda item: len(item[0]))
        chunks.extend(bucket[j : j + size] for j in range(0, len(bucket), size))
    rng.shuffle(chunks)
    return DataLoader(
        chunks,
        batch_size=None,
        collate_fn=batch,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def save_atomic(obj, file):
    temp = file.with_suffix(file.suffix + ".tmp")
    torch.save(obj, temp)
    temp.replace(file)


def log_epoch(writer, report, epoch, loss, score):
    if writer is None:
        return
    writer.add_scalar("train/epoch_loss", loss, epoch)
    writer.add_scalar("dev/macro_f1", score, epoch)
    for mode, result in report.items():
        values = result["model"]
        for label in ("comma", "period"):
            writer.add_scalar(f"dev/{mode}/f1_{label}", values[label]["f1"], epoch)
        writer.add_scalar(f"dev/{mode}/macro_f1", values["macro_f1"], epoch)
        writer.add_scalar(f"dev/{mode}/error_rate", values["error_rate"], epoch)
    writer.flush()


def train_epoch(
    model,
    loader,
    opt,
    scaler,
    scheduler,
    loss_fn,
    device,
    precision,
    cfg,
    args,
    epoch,
    writer,
):
    model.train()
    prefix = f"epoch {epoch}/{args.epochs}"
    total = len(loader)
    started = monotonic()
    processed = 0
    weighted_loss = torch.zeros((), device=device)
    denom = torch.zeros((), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bar = tqdm(loader, desc=prefix, disable=not sys.stderr.isatty())
    for step, (ids, marks, y) in enumerate(bar, 1):
        processed += len(ids)
        ids, marks, y = (x.to(device, non_blocking=True) for x in (ids, marks, y))
        opt.zero_grad(set_to_none=True)
        amp = (
            torch.autocast(
                "cuda", dtype=torch.bfloat16 if precision == "bf16" else torch.float16
            )
            if precision != "fp32"
            else nullcontext()
        )
        with amp:
            loss = loss_fn(model(ids, marks).transpose(1, 2), y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg.get("gradient_clip", 1.0),
            error_if_nonfinite=not scaler.is_enabled(),
        )
        scale = scaler.get_scale()
        lr = opt.param_groups[0]["lr"]
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale:
            scheduler.step()
        weight = (loss_fn.weight[y.clamp_min(0)] * (y != IGNORE)).sum()
        weighted_loss += loss.detach() * weight
        denom += weight
        if step in (1, total) or step % args.log_every == 0:
            value = loss.item()
            elapsed = monotonic() - started
            rate = processed / elapsed
            eta = elapsed * (total - step) / step
            if device.type == "cuda":
                memory = torch.cuda.max_memory_allocated() / 2**20
            elif device.type == "mps":
                memory = torch.mps.current_allocated_memory() / 2**20
            else:
                memory = None
            mem = f" | GPU {memory:.0f} MiB" if memory is not None else ""
            msg = f"{prefix} | batch {step}/{total} ({step / total:.1%}) | loss {value:.4f} | lr {lr:.3g} | {rate:.1f} rows/s | train ETA {eta:.0f}s{mem}"
            if bar.disable:
                print(msg, flush=True)
            else:
                bar.write(msg)
            if writer is not None:
                for tag, v in (
                    ("loss", value),
                    ("lr", lr),
                    ("rows_per_second", rate),
                    ("gpu_mib", memory),
                ):
                    if v is not None:
                        writer.add_scalar(f"train/{tag}", v, scheduler.last_epoch)
    return (weighted_loss / denom).item()


def train(args):
    cfg = yaml.safe_load(Path(args.config).read_text())
    device, precision = hardware(args.device, args.precision)
    path = Path(args.out)
    path.mkdir(parents=True, exist_ok=True)
    if args.resume and not (path / "last.pt").exists():
        raise FileNotFoundError(f"No resume checkpoint at {path}/last.pt")
    if not args.resume and (path / "last.pt").exists():
        raise ValueError(f"{path}/last.pt exists. Use --resume or a new --out")
    print(
        f"device {device} | precision {precision} | Loading {args.data} ...", flush=True
    )
    digest = dataset_sha256(args.data)
    splits, data = split_data(args.data, args.seed)
    meta = {
        "config": cfg,
        "vocab": vocabulary(data["train"], cfg["vocab_size"]),
        "seed": args.seed,
        "splits": splits,
        "labels": ["NONE", "COMMA", "PERIOD"],
        "data_sha256": digest,
    }
    torch.manual_seed(args.seed)
    model = ViPunctSmall(cfg).to(device)
    print(
        f"parameters {sum(p.numel() for p in model.parameters())} | train {len(data['train'])} | dev {len(data['dev'])}",
        flush=True,
    )
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
    )
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(cfg["weights"], dtype=torch.float, device=device)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    start, best, stale = 0, -1, 0
    best_restore = -1
    state = None
    if args.resume:
        state = torch.load(path / "last.pt", map_location="cpu", weights_only=True)
        if state["meta"] != meta or state["batch_size"] != args.batch_size:
            raise ValueError(
                "Resume requires the same data, seed, model configuration and batch size"
            )
        start, best, stale = state["epoch"], state["best"], state["stale"]
        best_restore = state.get("best_restore", -1)
        if start >= args.epochs:
            print(f"Already finished {start} epochs")
            return
    if not 0 <= cfg.get("warmup_ratio", 0.1) < 1:
        raise ValueError("warmup_ratio must be in [0,1)")
    print("Preparing first batch ...", flush=True)
    first = train_loader(data["train"], meta, args, start + 1, device)
    total = args.epochs * len(first)
    warmup = int(total * cfg.get("warmup_ratio", 0.1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: schedule_factor(s, total, warmup)
    )
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        if args.epochs != state["epochs"]:
            opt.param_groups[0]["lr"] = cfg["learning_rate"] * schedule_factor(
                scheduler.last_epoch, total, warmup
            )
        print(f"Resuming after epoch {start} | step {scheduler.last_epoch}", flush=True)
        del state
    writer = nullcontext()
    if not args.no_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(path / "tb"))
    with writer as log:
        for epoch in range(start + 1, args.epochs + 1):
            # Epoch-specific seeds also reproduce dropout and shuffling after a restart.
            torch.manual_seed(args.seed + epoch)
            if epoch == start + 1:
                loader = first
                del first
            else:
                loader = train_loader(data["train"], meta, args, epoch, device)
            loss = train_epoch(
                model,
                loader,
                opt,
                scaler,
                scheduler,
                loss_fn,
                device,
                precision,
                cfg,
                args,
                epoch,
                log,
            )
            del loader
            report = evaluate(
                data["dev"],
                meta,
                runner(model),
                progress=True,
                batch_size=args.batch_size,
            )
            score = sum(r["model"]["macro_f1"] for r in report.values()) / len(report)
            restore = report["restore"]["model"]["macro_f1"]
            restore_improved = restore > best_restore
            best_restore = max(restore, best_restore)
            improved = score > best
            best = max(score, best)
            stale = 0 if improved else stale + 1
            print(
                f"epoch {epoch} loss {loss:.4f} dev {score:.4f} best {best:.4f} restore {restore:.4f} best_restore {best_restore:.4f} stale {stale}",
                flush=True,
            )
            log_epoch(log, report, epoch, loss, score)
            checkpoint = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "meta": meta,
                "epoch": epoch,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "stale": stale,
                "best": best,
                "best_restore": best_restore,
                "dev": report,
            }
            if improved:
                save_atomic(checkpoint, path / "best.pt")
                save_inference(model, meta, epoch, path)
            if restore_improved:
                save_inference(model, meta, epoch, path / "restore")
                print(f"Saved best restore in {path}/restore", flush=True)
            save_atomic(checkpoint, path / "last.pt")
            print(
                f"Saved {path}/last.pt" + (" and best.pt" if improved else ""),
                flush=True,
            )
            if args.patience and stale >= args.patience:
                print(
                    f"Early stopping after {stale} epochs without improvement",
                    flush=True,
                )
                break


def save_inference(model, meta, epoch, path):
    path.mkdir(parents=True, exist_ok=True)
    save_atomic(model.state_dict(), path / "model.pt")
    tmp = path / "meta.json.tmp"
    tmp.write_text(json.dumps({**meta, "epoch": epoch}, ensure_ascii=False, indent=2))
    tmp.replace(path / "meta.json")


def load_model(path, meta):
    model = ViPunctSmall(meta["config"])
    model.load_state_dict(
        torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()
