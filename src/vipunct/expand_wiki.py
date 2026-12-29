"""Extend Wikipedia train without changing the original evaluation splits."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from .build_wiki import SHA256, pages_from_file, paragraph, signatures
from .text import tokenize

SHARDS = (
    SHA256,
    "d1e724ebca841a6ca38d7b32a62cb99e81c32368ae05f48c779f5f11d0122b35",
    "f364415cd7ccffc02651843ef2a12a80c5e217a08274b930bc1a1746b544622f",
    "0f5c15b2c8836c02547c796a817dd85b980897916259ed9e8f76580482f0cb77",
)


def signature_hashes(tokens):
    return {
        hashlib.blake2b(key.encode(), digest_size=16).digest()
        for key in signatures(tokens)
    }


def expand(base, raw, out, target, seed):
    seen = set()
    held_out = set()
    documents = Counter()
    counts = Counter()
    with (out / "train.jsonl").open("w", encoding="utf8") as train:
        for name in ("dev", "test", "train"):
            file = base / f"{name}.jsonl"
            for line in file.read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                seen.update(signature_hashes(tokenize(row["text"])))
                counts[name] += 1
                if name == "train":
                    documents[row["doc_id"]] += 1
                    train.write(line + "\n")
                else:
                    held_out.add(row["doc_id"])
            if name != "train":
                shutil.copyfile(file, out / file.name)
        original = counts["train"]
        for i, digest in enumerate(SHARDS):
            if counts["train"] >= target:
                break
            for page in pages_from_file(raw / f"vi-{i}.parquet", seed, digest):
                doc = f"vi:{page['id']}"
                if doc in held_out or documents.get(doc, 0) >= 2:
                    continue
                for line in page["text"].splitlines():
                    item = paragraph(line)
                    if not item:
                        continue
                    text, tokens = item
                    labels = [token.label for token in tokens]
                    if 1 not in labels and labels.count(2) < 2:
                        continue
                    keys = signature_hashes(tokens)
                    if not seen.isdisjoint(keys):
                        continue
                    seen.update(keys)
                    train.write(
                        json.dumps(
                            {"doc_id": doc, "source": page["url"], "text": text},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    documents[doc] += 1
                    counts["train"] += 1
                    if counts["train"] >= target or documents[doc] >= 2:
                        break
                if counts["train"] >= target:
                    break
            print(f"Shard {i} | {counts['train']} train paragraphs", flush=True)
    stats = {
        "seed": seed,
        "original_train": original,
        "added_train": counts["train"] - original,
        "train_documents": len(documents),
        "paragraphs": dict(counts),
        "sha256": {},
    }
    for name in counts:
        with (out / f"{name}.jsonl").open("rb") as file:
            stats["sha256"][name] = hashlib.file_digest(file, "sha256").hexdigest()
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("data/wiki_vi"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/wiki_vi_expanded"))
    parser.add_argument("--train-target", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    try:
        stats = expand(args.base, args.raw, args.out, args.train_target, args.seed)
    except Exception:
        shutil.rmtree(args.out)
        raise
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
