"""Prepare lowercase ASR labels from the diverse corpus and supplementary QA."""

import argparse
import hashlib
import itertools
import json
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .build_diverse import SPACE_BEFORE_MARK, lowercase
from .data import dataset_sha256
from .text import ASR_MARKS, IGNORE, tokenize

CHAT = "https://huggingface.co/datasets/5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca/tree/3a1bef5b6681fe78eeaa25a97c4da1a2a1145a9e"
NATURAL = "https://huggingface.co/datasets/lamhieu/naturalqa_dialogue_vi/tree/6769021587f0be942761c750789b0eed9c91d49a"
QUESTION = re.compile(
    r"\b(ai|gì|nào|đâu|bao nhiêu|bao lâu|bao giờ|tại sao|vì sao|làm sao|mấy)\b"
)
BAD = re.compile(
    r"https?://|www\.|[{}<>#@*=|_\[\]\\`]|\d{7}|[.?!]{2,}|\n|\b(the|and|with|from|what|how|which)\b"
)
VI = re.compile("[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]")


def clean(text):
    text = SPACE_BEFORE_MARK.sub("", lowercase(text))
    return re.sub(r"(?<=\w)!(?=\s|$)", ".", text)


def key(tokens):
    return hashlib.sha256(" ".join(t.key for t in tokens).encode()).digest()


def chat_rows(path):
    for doc in json.loads(path.read_text()):
        turns = doc["conversations"]
        for i, (q, a) in enumerate(itertools.pairwise(turns)):
            if q["from"] != "human" or a["from"] != "gpt":
                continue
            question, answer = q["value"], a["value"]
            if BAD.search(question.lower()):
                continue
            question = clean(question)
            answer = clean(answer.split("\n")[0])
            if len(answer.split()) > 90:
                answer = answer.split(". ", 1)[0] + "." if ". " in answer else ""
            if not (
                question.endswith("?")
                and question.count("?") == 1
                and VI.search(question)
                and 4 <= len(question.split()) <= 45
            ):
                continue
            pair = (
                answer.endswith(".")
                and 4 <= len(answer.split()) <= 90
                and VI.search(answer)
                and not BAD.search(answer)
                and "?" not in answer
            )
            parts = [question, answer] if pair else [question]
            fold = int(hashlib.sha256(doc["id"].encode()).hexdigest(), 16) % 100
            split = "dev" if fold == 0 else "test" if fold == 1 else "train"
            yield (
                split,
                {
                    "doc_id": "chat:" + doc["id"],
                    "turn": i,
                    "source": CHAT,
                    "corpus": "chat",
                    "text": " ".join(parts),
                },
                parts,
            )


def natural_rows(path):
    import pyarrow.parquet as pq

    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(2048):
        for item in batch.to_pylist():
            offset += 1
            user = item["messages"][0]
            text = clean(user["content"])
            if user["role"] != "user" or not 5 <= len(text.split()) <= 30:
                continue
            if (
                not QUESTION.search(text)
                or re.search(
                    r"\b(không biết|tôi muốn|tôi cần|hãy|tìm kiếm|bất kỳ|không ai)\b",
                    text,
                )
                or BAD.search(text)
                or re.search(r"[.?!:;]", text)
            ):
                continue
            yield {
                "doc_id": f"nqa:{offset}",
                "corpus": "naturalqa_weak",
                "source": NATURAL,
                "text": text + "?",
            }


def build(base, raw, out, *, weak=True):
    if out.exists():
        raise FileExistsError(out)
    stats = {}
    seen = set()
    chats = list(chat_rows(raw / "vi_chat.json"))
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / out.name
        dest.mkdir()
        for split in ("dev", "test", "train"):
            counts = Counter()
            sources = {}
            with (dest / f"{split}.jsonl").open("w", encoding="utf8") as output:

                def write(row, parts=(), counts=counts, sources=sources):
                    tokens = tokenize(row["text"], marks=ASR_MARKS)
                    keys = {key(tokens), *(key(tokenize(part)) for part in parts)}
                    labels = Counter(t.label for t in tokens if t.label != IGNORE)
                    if row["corpus"] == "naturalqa_weak" and not labels[3]:
                        return
                    if not labels or not keys.isdisjoint(seen):
                        return
                    seen.update(keys)
                    values = {
                        "rows": 1,
                        "none": labels[0],
                        "comma": labels[1],
                        "period": labels[2],
                        "question": labels[3],
                    }
                    counts.update(values)
                    sources.setdefault(row["corpus"], Counter()).update(values)
                    row["input"] = " ".join(t.key for t in tokens)
                    row["labels"] = [t.label for t in tokens]
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")

                with (base / f"{split}.jsonl").open(encoding="utf8") as f:
                    for line in f:
                        row = json.loads(line)
                        row["text"] = clean(row["text"])
                        write(row)
                for group, row, parts in chats:
                    if group == split:
                        write(row, parts)
                if split == "train" and weak:
                    print("Before weak labels", counts, flush=True)
                    candidates = list(natural_rows(raw / "naturalqa.parquet"))
                    random.Random(42).shuffle(candidates)
                    for row in candidates:
                        if counts["question"] >= 50000:
                            break
                        write(row)
                    if counts["question"] < 50000:
                        raise ValueError("Insufficient distinct questions")
            stats[split] = {"total": dict(counts), "sources": sources}
        stats["sha256"] = dataset_sha256(dest)
        stats["raw_sha256"] = {}
        stats["labels"] = {
            "none": 0,
            "comma": 1,
            "period": 2,
            "question": 3,
            "ignore": IGNORE,
        }
        stats["base_sha256"] = dataset_sha256(base)
        for file in ["vi_chat.json", "naturalqa.parquet"] if weak else ["vi_chat.json"]:
            with (raw / file).open("rb") as f:
                stats["raw_sha256"][file] = hashlib.file_digest(f, "sha256").hexdigest()
        (dest / "stats.json").write_text(json.dumps(stats, indent=2))
        dest.rename(out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, default=Path("data/vi_punct_diverse_novels")
    )
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/vi_punct_asr_v2"))
    parser.add_argument(
        "--no-weak",
        action="store_true",
        help="Only use source punctuation for questions",
    )
    args = parser.parse_args()
    build(args.base, args.raw, args.out, weak=not args.no_weak)
