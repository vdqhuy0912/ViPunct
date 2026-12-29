"""Build a deterministic Vietnamese punctuation corpus from a verified Wikipedia shard."""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .data import split_ids
from .text import IGNORE, render, tokenize

SOURCE = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/train-00000-of-00004.parquet"
SHA256 = "ec53cc9899be9287b10785c794745eeef94b2df52970ba2ebd1808bfa8d1599a"
BAD = re.compile(
    r"https?://|www\.|@|[{}<>\[\]|*=#_�]|\d{8}|[.,]{2}|\s[.,]|[.,][^\s\d]|\(\s*\)"
)
VI = {
    "và",
    "là",
    "các",
    "của",
    "trong",
    "được",
    "có",
    "những",
    "từ",
    "vào",
    "với",
    "đến",
    "một",
    "cho",
    "đã",
    "này",
    "tại",
    "khi",
    "người",
    "theo",
    "cũng",
    "không",
    "ở",
    "để",
    "năm",
    "về",
    "sau",
    "như",
    "ông",
    "nhưng",
    "bởi",
    "đó",
    "trên",
    "còn",
    "giữa",
}


MIXED = re.compile(
    r"\b(?:the|and|with|from|for|of|was|are|this|has|its|were|which|that|found|is|to|in)\b",
    re.IGNORECASE,
)
TEMPLATE = re.compile(
    r"là một (?:loài|chi|họ|phân loài) |sải cánh|thuộc họ |là một xã thuộc|theo điều tra dân số",
    re.IGNORECASE,
)


def paragraph(line):
    text = " ".join(unicodedata.normalize("NFC", line).split())
    if not (85 <= len(text) <= 1600 and text[0].isupper() and text.endswith(".")):
        return None
    if BAD.search(text) or text.count("(") != text.count(")") or text.count('"') % 2:
        return None
    if TEMPLATE.search(text) or len(MIXED.findall(text)) >= 2:
        return None
    if any(part and part[0].islower() for part in text.split(". ")[1:]):
        return None
    words = text.lower().split()
    if not 22 <= len(words) <= 220 or sum(w in VI for w in words) < max(
        3, len(words) // 14
    ):
        return None
    tokens = tokenize(text)
    labels = Counter(t.label for t in tokens)
    if (
        not 22 <= len(tokens) <= 220
        or tokens[-1].label != 2
        or labels[IGNORE] > len(tokens) * 0.08
    ):
        return None
    if (
        labels[1] + labels[2] > len(tokens) * 0.18
        or len(set(words)) < len(words) * 0.38
    ):
        return None
    return text, tokens


def signatures(tokens):
    # Drop repeated full paragraphs and repeated long sentences, ignoring numbers.
    keys = [re.sub(r"\d+", "0", t.key) for t in tokens]
    result = {" ".join(keys)}
    # Reject matching spans even inside different sentences.
    for j in range(len(keys) - 13):
        result.add(" ".join(keys[j : j + 14]))
    start = 0
    for i, t in enumerate(tokens, 1):
        if t.label == 2:
            if i - start >= 10:
                result.add(" ".join(keys[start:i]))
            start = i
    return result


def select(pages, limit, seed):
    rng = random.Random(seed)
    seen = set()
    rows = []
    for page in pages:
        lines = page["text"].splitlines()
        rng.shuffle(lines)
        taken = 0
        for line in lines:
            item = paragraph(line)
            if not item:
                continue
            text, tokens = item
            keys = signatures(tokens)
            if not seen.isdisjoint(keys):
                continue
            seen.update(keys)
            rows.append(
                {"doc_id": "vi:" + str(page["id"]), "source": page["url"], "text": text}
            )
            taken += 1
            if len(rows) >= limit:
                return rows
            if taken == 2:
                break
    return rows


def pages_from_file(path, seed, expected_digest=SHA256):
    import pyarrow.parquet as pq

    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected_digest:
            raise ValueError("Unexpected Wikipedia shard SHA256")
    parquet = pq.ParquetFile(path)
    groups = list(range(parquet.num_row_groups))
    random.Random(seed).shuffle(groups)
    for group in groups:
        for batch in parquet.iter_batches(
            batch_size=512, row_groups=[group], columns=["id", "url", "text"]
        ):
            yield from batch.to_pylist()


def save(rows, out, seed):
    ids = split_ids({row["doc_id"] for row in rows}, seed)
    by_doc = {doc: [] for docs in ids.values() for doc in docs}
    out.mkdir(parents=True, exist_ok=True)
    stats = {"source": SOURCE, "sha256": SHA256, "seed": seed, "splits": {}}
    for row in rows:
        by_doc[row["doc_id"]].append(row)
    grouped = {
        name: [row for doc in docs for row in by_doc[doc]] for name, docs in ids.items()
    }
    vocab = set()
    with (out / "corpus.jsonl").open("w", encoding="utf8") as corpus:
        for name, group in grouped.items():
            counts = Counter()
            freq = Counter()
            multi = 0
            with (out / f"{name}.jsonl").open("w", encoding="utf8") as file:
                for row in group:
                    tokens = tokenize(row["text"])
                    labels = [t.label for t in tokens]
                    if render(row["text"], tokens, labels) != row["text"]:
                        raise ValueError(row["doc_id"])
                    counts.update(labels)
                    freq.update(t.key for t in tokens)
                    multi += labels.count(2) > 1
                    line = json.dumps(row, ensure_ascii=False) + "\n"
                    corpus.write(line)
                    file.write(line)
            if name == "train":
                vocab = {word for word, _ in freq.most_common(15998)}
            stats["splits"][name] = {
                "docs": len(ids[name]),
                "paragraphs": len(group),
                "multi_sentence": multi,
                "tokens": counts.total(),
                "none": counts[0],
                "comma": counts[1],
                "period": counts[2],
                "ignored": counts[IGNORE],
                "oov_rate": sum(n for w, n in freq.items() if w not in vocab)
                / counts.total(),
            }
    with (out / "corpus.jsonl").open("rb") as file:
        stats["corpus_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw/vi-0.parquet"))
    p.add_argument("--out", type=Path, default=Path("data/wiki_vi"))
    p.add_argument("--limit", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rows = select(pages_from_file(args.raw, args.seed), args.limit, args.seed)
    print(json.dumps(save(rows, args.out, args.seed), indent=2))


if __name__ == "__main__":
    main()
