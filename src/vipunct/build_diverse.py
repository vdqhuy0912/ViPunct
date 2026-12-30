"""Build a lowercased Vietnamese corpus with more question, colon and exclamation marks."""

import argparse
import bz2
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import dataset_sha256
from .text import EXTENDED_MARKS, IGNORE, tokenize

VTB_REV = "4216d3aed0fa8a11d61284df0776a8a17d7fe6aa"
VTB = f"https://github.com/UniversalDependencies/UD_Vietnamese-VTB/blob/{VTB_REV}"
SPLITS = ("dev", "test", "train")
LABELS = ("none", "comma", "period", "question", "colon", "exclamation")
SPACE_BEFORE_MARK = re.compile(r" +(?=[,.?!:])")


def lowercase(text):
    return unicodedata.normalize("NFC", " ".join(text.split()).lower())


def vtb_rows(raw, split):
    file = raw / f"vi_vtb-ud-{split}.conllu"
    sent_id = None
    with file.open(encoding="utf8") as source:
        for line in source:
            if line.startswith("# sent_id ="):
                sent_id = line.split("=", 1)[1].strip()
            elif line.startswith("# text =") and sent_id:
                yield {
                    "doc_id": f"vtb:{split}:{sent_id}",
                    "source": f"{VTB}/{file.name}",
                    "source_id": sent_id,
                    "license": "CC-BY-SA-4.0",
                    "text": SPACE_BEFORE_MARK.sub("", line.split("=", 1)[1]),
                }
                sent_id = None


def tatoeba_rows(raw):
    with bz2.open(
        raw / "vie_sentences_detailed.tsv.bz2", "rt", encoding="utf8"
    ) as source:
        for line in source:
            sentence_id, language, text, owner, *_ = line.rstrip("\n").split("\t")
            if language == "vie" and owner not in ("", r"\N"):
                yield {
                    "doc_id": f"tatoeba:{sentence_id}",
                    "source": f"https://tatoeba.org/en/sentences/show/{sentence_id}",
                    "contributor": owner,
                    "license": "CC-BY-2.0-FR",
                    "text": text,
                }


def wiki_rows(base, split):
    with (base / f"{split}.jsonl").open(encoding="utf8") as source:
        for line in source:
            yield json.loads(line)


def novel_rows(path):
    works = {}
    rows = defaultdict(list)
    with path.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            split = row.pop("split")
            work = row["doc_id"]
            if split not in SPLITS or works.setdefault(work, split) != split:
                raise ValueError(f"Invalid or conflicting split for {work}: {split}")
            rows[split].append(row)
    return rows


def build(base, raw, out, *, novels=None):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    counts = defaultdict(Counter)
    duplicates = Counter()

    def write(row, split, source, output, *, rare_only=False):
        text = lowercase(row["text"])
        tokens = tokenize(text, marks=EXTENDED_MARKS)
        labels = [token.label for token in tokens if token.label != IGNORE]
        if not labels or (rare_only and not any(label >= 3 for label in labels)):
            return
        key = hashlib.sha256("\0".join(token.key for token in tokens).encode()).digest()
        if key in seen:
            duplicates[source] += 1
            return
        seen.add(key)
        output.write(
            json.dumps({**row, "text": text, "corpus": source}, ensure_ascii=False)
        )
        output.write("\n")
        counts[split, source].update(LABELS[label] for label in labels)
        counts[split, source]["rows"] += 1

    with TemporaryDirectory(dir=out.parent) as directory:
        staging = Path(directory) / out.name
        staging.mkdir()
        with ExitStack() as stack:
            outputs = {
                split: stack.enter_context(
                    (staging / f"{split}.jsonl").open("w", encoding="utf8")
                )
                for split in SPLITS
            }
            # Preserve the assignment of every existing Wikipedia example.
            for split in SPLITS:
                for row in wiki_rows(base, split):
                    write(row, split, "wiki", outputs[split])
            for split in SPLITS:
                for row in vtb_rows(raw, split):
                    write(row, split, "ud_vtb", outputs[split])
            for row in tatoeba_rows(raw):
                write(row, "train", "tatoeba", outputs["train"], rare_only=True)
            if novels is not None:
                for split, rows in sorted(
                    novel_rows(novels).items(), key=lambda item: SPLITS.index(item[0])
                ):
                    for row in rows:
                        write(
                            row,
                            split,
                            "wikisource_novels",
                            outputs[split],
                            rare_only=True,
                        )
        stats = {
            "sha256": dataset_sha256(staging),
            "source_sha256": {},
            "splits": {
                split: {
                    source: dict(counts[split, source])
                    for group, source in counts
                    if group == split
                }
                for split in SPLITS
            },
            "duplicates_dropped": dict(duplicates),
        }
        for name in (
            *[f"vi_vtb-ud-{split}.conllu" for split in SPLITS],
            "vie_sentences_detailed.tsv.bz2",
        ):
            with (raw / name).open("rb") as file:
                stats["source_sha256"][name] = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()
        if novels is not None:
            with novels.open("rb") as file:
                stats["source_sha256"][novels.name] = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()
        (staging / "stats.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf8"
        )
        staging.rename(out)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("data/wiki_vi_expanded"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/vi_punct_diverse"))
    parser.add_argument(
        "--novels", type=Path, help="JSONL created by vipunct.fetch_novels"
    )
    args = parser.parse_args()
    print(
        json.dumps(build(args.base, args.raw, args.out, novels=args.novels), indent=2)
    )


if __name__ == "__main__":
    main()
