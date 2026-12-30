"""Fine-tune BamiBERT with the PhoPunct BiLSTM-CRF head for ViPunct.

Encoder, first-subword gathering, BiLSTM and CRF follow the official PhoPunct
WordTagger (aisia-research-lab/PhoPunct, 56d5245, MIT, see licenses/PhoPunct-MIT.txt).
"""

import argparse
import json
import sys
from contextlib import nullcontext
from functools import lru_cache, partial
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)
from torch.utils.data import DataLoader
from torchcrf import CRF
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import dataset_sha256, split_data
from .text import IGNORE, render, tokenize
from .train import hardware, metrics, save_atomic

BAMIBERT = "Qualcomm-AI-Research/BamiBERT"
MAX_SUBWORDS = 256


class PhoPunct(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.lstm = nn.LSTM(
            encoder.config.hidden_size, 128, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(256, 3)
        self.crf = CRF(3, batch_first=True)

    def emissions(self, ids, starts, lengths, pad_id):
        hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(pad_id))[0]
        gathered = hidden.gather(
            1, starts.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        )
        packed = pack_padded_sequence(
            gathered, lengths, batch_first=True, enforce_sorted=False
        )
        # The CPU oneDNN kernel can reject packed bidirectional sequences.
        backend = (
            torch.backends.mkldnn.flags(enabled=False)
            if ids.device.type == "cpu"
            else nullcontext()
        )
        with backend:
            contextual, _ = self.lstm(packed)
        padded, _ = pad_packed_sequence(contextual, batch_first=True)
        return self.classifier(self.dropout(padded)).float()


class Alignment:
    """Keep the encoder context and expose only editable gaps to the CRF."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.pad_id = tokenizer.pad_token_id
        self.start_id = tokenizer.bos_token_id
        if self.start_id is None:
            self.start_id = tokenizer.cls_token_id
        self.end_id = tokenizer.eos_token_id
        if self.end_id is None:
            self.end_id = tokenizer.sep_token_id
        if None in (self.pad_id, self.start_id, self.end_id, tokenizer.unk_token_id):
            raise ValueError(
                "Encoder tokenizer must have padding, start, end and unknown IDs"
            )
        self.pieces = lru_cache(maxsize=65536)(self.encode_token)

    def encode_token(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        return (
            ids if 0 < len(ids) <= MAX_SUBWORDS - 2 else [self.tokenizer.unk_token_id]
        )

    def chunks(self, row):
        ids, starts, indices = [self.start_id], [], []
        for index, token in enumerate(row):
            # BamiBERT byte-level BPE distinguishes "app" from " app".
            # Treat each encoder window as an independent space-joined string.
            pieces = self.pieces(" " + token.key if len(ids) > 1 else token.key)
            if len(ids) + len(pieces) >= MAX_SUBWORDS:
                if starts:
                    yield ids + [self.end_id], starts, indices
                ids, starts, indices = [self.start_id], [], []
                pieces = self.pieces(token.key)
            if token.label != IGNORE:
                starts.append(len(ids))
                indices.append(index)
            ids.extend(pieces)
        if starts:
            yield ids + [self.end_id], starts, indices

    def examples(self, rows):
        return [
            (ids, starts, [row[i].label for i in indices])
            for row in rows
            for ids, starts, indices in self.chunks(row)
        ]


def collate(examples, pad_id):
    ids, starts, labels = zip(*examples, strict=True)
    lengths = torch.tensor([len(row) for row in labels])
    return (
        pad_sequence(
            [torch.tensor(row) for row in ids], batch_first=True, padding_value=pad_id
        ),
        pad_sequence([torch.tensor(row) for row in starts], batch_first=True),
        pad_sequence(
            [torch.tensor(row) for row in labels],
            batch_first=True,
            padding_value=IGNORE,
        ),
        lengths,
    )


def loader(examples, pad_id, batch_size, *, shuffle=False):
    if not examples:
        raise ValueError("No editable gaps found")
    return DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=partial(collate, pad_id=pad_id),
    )


@torch.no_grad()
def score(model, data, device, pad_id):
    model.eval()
    gold, pred = [], []
    for step, (ids, starts, labels, lengths) in enumerate(data, 1):
        logits = model.emissions(ids.to(device), starts.to(device), lengths, pad_id)
        mask = labels.ne(IGNORE)
        gold.extend(labels[mask].tolist())
        for row in model.crf.decode(logits, mask.to(device)):
            pred.extend(row)
        if step == 1 or step % 50 == 0 or step == len(data):
            print(
                f"restore evaluation | batch {step}/{len(data)}",
                file=sys.stderr,
                flush=True,
            )
    return {"model": metrics(gold, pred), "unchanged": metrics(gold, [0] * len(gold))}


def train(args, device):
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "best.pt").exists():
        raise ValueError(f"{args.out}/best.pt already exists. Use a new --out.")
    torch.manual_seed(args.seed)
    print(f"Loading {args.backbone} and {args.data} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    alignment = Alignment(tokenizer)
    _, rows = split_data(args.data, args.seed)
    train_rows = rows["train"][: args.limit]
    dev_rows = rows["dev"][: args.limit]
    train_data = loader(
        alignment.examples(train_rows), alignment.pad_id, args.batch_size, shuffle=True
    )
    dev_data = loader(alignment.examples(dev_rows), alignment.pad_id, args.batch_size)
    print(
        f"{len(train_rows)} train paragraphs, {len(dev_rows)} dev paragraphs",
        flush=True,
    )
    config = AutoConfig.from_pretrained(args.backbone)
    encoder_options = (
        {"add_pooling_layer": False} if config.model_type == "roberta" else {}
    )
    encoder = AutoModel.from_pretrained(args.backbone, config=config, **encoder_options)
    if args.gradient_checkpointing:
        encoder.gradient_checkpointing_enable()
    model = PhoPunct(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total = len(train_data) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * 0.06), total)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if tokenizer.is_fast:
        tokenizer.save_pretrained(args.out, legacy_format=False)
    else:
        tokenizer.save_pretrained(args.out)
    encoder.config.save_pretrained(args.out)
    manifest = {
        "seed": args.seed,
        "data_sha256": dataset_sha256(args.data),
        "backbone": args.backbone,
        "encoder_options": encoder_options,
    }
    (args.out / "run.json").write_text(json.dumps(manifest, indent=2))
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (ids, starts, labels, lengths) in enumerate(train_data, 1):
            ids, starts, labels = (t.to(device) for t in (ids, starts, labels))
            mask = labels.ne(IGNORE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                logits = model.emissions(ids, starts, lengths, alignment.pad_id)
            loss = -model.crf(
                logits, labels.masked_fill(~mask, 0), mask, reduction="token_mean"
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            if step == 1 or step % args.log_every == 0 or step == len(train_data):
                print(
                    f"epoch {epoch}/{args.epochs} | batch {step}/{len(train_data)} | loss {loss.item():.4f}",
                    flush=True,
                )
        report = score(model, dev_data, device, alignment.pad_id)
        f1 = report["model"]["macro_f1"]
        print(f"epoch {epoch} | dev restore macro-F1 {f1:.4f}", flush=True)
        if f1 > best:
            best = f1
            save_atomic(model.state_dict(), args.out / "best.pt")
            (args.out / "dev_restore.json").write_text(
                json.dumps({"restore": report}, indent=2)
            )


@torch.no_grad()
def predict(model, alignment, text, device):
    row = tokenize(text)
    labels = [token.label for token in row]
    for ids, starts, indices in alignment.chunks(row):
        logits = model.emissions(
            torch.tensor([ids], device=device),
            torch.tensor([starts], device=device),
            [len(starts)],
            alignment.pad_id,
        )
        mask = torch.ones(logits.shape[:2], dtype=torch.bool, device=device)
        for index, label in zip(
            indices, model.crf.decode(logits, mask)[0], strict=True
        ):
            labels[index] = label
    return render(text, row, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "evaluate", "predict"):
        p = commands.add_parser(name)
        p.add_argument("--out", type=Path, default=Path("artifacts/phopunct"))
        p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
        if name != "predict":
            p.add_argument("--data", type=Path, default=Path("data/wiki_vi_expanded"))
            p.add_argument("--batch-size", type=int, default=4)
            p.add_argument(
                "--limit", type=int, help="Limit paragraphs per split for a smoke test"
            )
        if name == "train":
            p.add_argument("--backbone", default=BAMIBERT)
            p.add_argument("--epochs", type=int, default=8)
            p.add_argument("--learning-rate", type=float, default=2e-5)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--log-every", type=int, default=50)
            p.add_argument("--gradient-checkpointing", action="store_true")
        elif name == "evaluate":
            p.add_argument("--split", choices=["dev", "test"], default="dev")
        else:
            p.add_argument("text")
    args = parser.parse_args()
    if any(
        getattr(args, key, None) is not None and getattr(args, key) <= 0
        for key in ("batch_size", "limit", "epochs", "learning_rate", "log_every")
    ):
        parser.error(
            "Batch size, limit, epochs, learning rate and log interval must be positive"
        )
    torch.set_num_threads(2)
    selected = args.device
    if selected == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    device, _ = hardware(selected, "fp32")
    if args.command == "train":
        return train(args, device)
    alignment = Alignment(
        AutoTokenizer.from_pretrained(
            args.out, use_fast=(args.out / "tokenizer.json").exists()
        )
    )
    run = json.loads((args.out / "run.json").read_text())
    encoder = AutoModel.from_config(
        AutoConfig.from_pretrained(args.out),
        **run.get("encoder_options", {}),
    )
    model = PhoPunct(encoder).to(device)
    model.load_state_dict(
        torch.load(args.out / "best.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    if args.command == "predict":
        print(predict(model, alignment, args.text, device))
    else:
        if dataset_sha256(args.data) != run["data_sha256"]:
            parser.error("Evaluation dataset differs from the training dataset")
        _, rows = split_data(args.data, run["seed"])
        data = loader(
            alignment.examples(rows[args.split][: args.limit]),
            alignment.pad_id,
            args.batch_size,
        )
        print(
            json.dumps(
                {"restore": score(model, data, device, alignment.pad_id)}, indent=2
            )
        )


if __name__ == "__main__":
    main()
