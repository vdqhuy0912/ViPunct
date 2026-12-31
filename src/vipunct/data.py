import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .text import IGNORE, MARKS, tokenize, windows

MODES = (
    "restore",
    "remove",
    "insert",
    "swap",
    "clean",
    "shift",
    "mixed",
    "random_crop",
)


def split_ids(docs, seed):
    keys = sorted(docs)
    if len(keys) < 3:
        raise ValueError("Need at least 3 unique documents")
    random.Random(seed).shuffle(keys)
    k = max(1, len(keys) // 10)
    return {"train": keys[2 * k :], "dev": keys[:k], "test": keys[k : 2 * k]}


def dataset_sha256(path):
    path = Path(path)
    if not path.is_dir():
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    digest = hashlib.sha256()
    for name in ("train", "dev", "test"):
        with (path / f"{name}.jsonl").open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    return digest.hexdigest()


def split_data(path, seed, *, with_text=False, marks=MARKS):
    path = Path(path)
    if not path.is_dir():
        with path.open(encoding="utf8") as source:
            return read_data(source, seed, with_text=with_text, marks=marks)
    ids, data = {}, {}
    assigned = set()
    # Read evaluation splits first so overlaps fail before any training.
    seen = set()
    for name in ("dev", "test", "train"):
        with (path / f"{name}.jsonl").open(encoding="utf8") as source:
            docs = read_docs(
                source, seen, strict=True, with_text=with_text, marks=marks
            )
        if not docs or not assigned.isdisjoint(docs):
            raise ValueError(f"Empty split or overlapping doc_id in {name}")
        assigned.update(docs)
        ids[name] = list(docs)
        data[name] = [row for rows in docs.values() for row in rows]
    return ids, data


def read_docs(source, seen, *, strict=False, with_text=False, marks=MARKS):
    docs = {}
    for line in source:
        if not line.strip():
            continue
        row = json.loads(line)
        tokens = tokenize(row["text"], marks=marks)
        key = tuple(t.key for t in tokens)
        if strict and key in seen:
            raise ValueError(f"Duplicate paragraph in explicit splits: {row['doc_id']}")
        if key in seen or not any(t.label != IGNORE for t in tokens):
            continue
        seen.add(key)
        item = (row["doc_id"], row["text"], tokens) if with_text else tokens
        docs.setdefault(row["doc_id"], []).append(item)
    return docs


def read_data(source, seed, *, with_text=False, marks=MARKS):
    docs = read_docs(source, set(), with_text=with_text, marks=marks)
    ids = split_ids(docs, seed)
    return ids, {
        name: [t for i in group for t in docs[i]] for name, group in ids.items()
    }


def vocabulary(rows, limit):
    count = Counter(t.key for row in rows for t in row)
    return {word: i for i, (word, _) in enumerate(count.most_common(limit - 2), 2)}


def corrupt(tokens, mode, rng):
    marks = [max(t.label, 0) for t in tokens]
    if mode == "restore":
        return [0] * len(tokens)
    if mode == "clean":
        return marks
    if mode == "shift":
        sources = [i for i, t in enumerate(tokens) if t.label > 0]
        rng.shuffle(sources)
        moved = 0
        for i in sources:
            choices = [
                j
                for j in range(max(0, i - 3), min(len(tokens), i + 4))
                if tokens[j].label == 0
                and marks[j] == 0
                and all(t.label != IGNORE for t in tokens[min(i, j) : max(i, j) + 1])
            ]
            if choices:
                j = rng.choice(choices)
                marks[j], marks[i] = marks[i], 0
                moved += 1
                if moved >= max(1, len(sources) // 3):
                    break
        return marks
    if mode == "mixed":
        punct = [i for i, t in enumerate(tokens) if t.label > 0]
        empty = [i for i, t in enumerate(tokens) if t.label == 0]
        rng.shuffle(punct)
        for k, i in enumerate(punct[: max(2, len(punct) // 3)]):
            marks[i] = 0 if k % 2 == 0 else 3 - marks[i]
        for i in rng.sample(empty, min(len(empty), max(1, len(empty) // 12))):
            marks[i] = rng.randint(1, 2)
        return marks
    if mode not in ("insert", "swap", "remove"):
        raise ValueError(f"Unknown noise mode: {mode}")
    indices = [
        i
        for i, t in enumerate(tokens)
        if t.label != IGNORE and (t.label == 0) == (mode == "insert")
    ]
    if indices:
        for i in rng.sample(indices, max(1, len(indices) // 3)):
            marks[i] = {"insert": rng.randint(1, 2), "swap": 3 - marks[i], "remove": 0}[
                mode
            ]
    return marks


def samples(rows, meta, rng, mode=None, *, with_context=False):
    cfg = meta["config"]
    weights = cfg.get(
        "augmentation", dict(zip(MODES, (30, 10, 10, 10, 10, 10, 10, 10)))
    )
    for row_index, row in enumerate(rows):
        crop_start = 0
        noise = mode or rng.choices(list(weights), list(weights.values()))[0]
        if noise == "random_crop":
            # Keep the real label at a mid-sentence cut; never add a period.
            ends = [i + 1 for i, t in enumerate(row[:-1]) if i >= 3 and t.label == 0]
            if ends:
                end = rng.choice(ends)
                crop_start = rng.randint(0, end // 3)
                row = row[crop_start:end]
            noise = "restore"
        ids = [meta["vocab"].get(t.key, 1) for t in row]
        marks = corrupt(row, noise, rng)
        for a, b, l, r in windows(len(row), cfg["max_length"], cfg["overlap"]):
            targets = [row[i].label if l <= i < r else IGNORE for i in range(a, b)]
            if any(y != IGNORE for y in targets):
                item = (ids[a:b], marks[a:b], targets)
                if with_context:
                    yield (*item, (row_index, crop_start + a, row[a:b]))
                else:
                    yield item
