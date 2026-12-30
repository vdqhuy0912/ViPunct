"""Extract prose paragraphs from a curated set of Vietnamese Wikisource novels."""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen

from .build_diverse import SPACE_BEFORE_MARK, lowercase
from .text import EXTENDED_MARKS, tokenize

SITE = "https://vi.wikisource.org"
AUTHOR = "Hồ Biểu Chánh"
WORKS = (
    ("Ngọn cỏ gió đùa", AUTHOR, "train", r"/Quyển_thứ_[^/]+/\(\d+\)"),
    ("Nhơn tình ấm lạnh", AUTHOR, "train", r"/Hồi_\d+"),
    ("Chúa tàu Kim Quy", AUTHOR, "train", r"/Phần_[12]/Chương_[IVX]+"),
    ("Ai làm được", AUTHOR, "dev", r"/Chương_[IVX]+"),
    ("Tố Tâm", "Hoàng Ngọc Phách", "test", r"/(?:Chương_1|chương_[IVX]+)"),
)
VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
EXCLUDE = {"ws-noexport", "reference", "reflist", "mw-references-wrap", "pagenum"}


class Prose(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.paragraphs = []
        self.parts = []
        self.depth = None

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            if tag == "br" and self.depth is not None:
                self.parts.append(" ")
            return
        classes = set(dict(attrs).get("class", "").split())
        in_body, blocked = self.stack[-1][1:] if self.stack else (False, False)
        in_body |= "mw-parser-output" in classes
        blocked |= tag in {"table", "sup", "style", "script"} or bool(classes & EXCLUDE)
        self.stack.append((tag, in_body, blocked))
        if tag == "p" and in_body and not blocked:
            self.parts = []
            self.depth = len(self.stack)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                if self.depth is not None and index < self.depth:
                    self.paragraphs.append("".join(self.parts))
                    self.depth = None
                del self.stack[index:]
                return

    def handle_data(self, data):
        if self.depth is not None and not self.stack[-1][2]:
            self.parts.append(data)


def fetch(title):
    url = f"{SITE}/wiki/{quote(title)}"
    request = Request(
        url,
        headers={
            "User-Agent": "ViPunctDataset/1.0 (Vietnamese punctuation corpus research)"
        },
    )
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf8")


def subpages(html, title):
    prefix = f"{title}/"
    links = {
        unquote(link).split("#", 1)[0]
        for link in re.findall(r'href="/wiki/([^"?]+)"', html)
    }
    return sorted(link for link in links if link.startswith(prefix))


def chapters(title, pattern):
    parent = title.replace(" ", "_")
    html = fetch(parent)
    links = set(subpages(html, parent))
    if title == "Ngọn cỏ gió đùa":
        for volume in sorted(links):
            if re.fullmatch(r"/Quyển_thứ_[^/]+", volume.removeprefix(parent)):
                links.update(subpages(fetch(volume), volume))
    result = sorted(
        link for link in links if re.fullmatch(pattern, link.removeprefix(parent))
    )
    if not result:
        raise ValueError(f"No chapters found for {title}")
    return result


def chapter_rows(chapter, title, author, split):
    html = fetch(chapter)
    source = f"{SITE}/wiki/{quote(chapter)}"
    revision = re.search(r'"wgRevisionId":(\d+)', html)
    if not revision:
        raise ValueError(f"No revision ID for {source}")
    parser = Prose()
    parser.feed(html)
    rows = []
    for index, paragraph in enumerate(parser.paragraphs, 1):
        text = lowercase(paragraph)
        text = SPACE_BEFORE_MARK.sub("", text)
        # Drop only surrounding quotation marks at paragraph boundaries.
        text = text.strip('«»“”" ').strip()
        tokens = tokenize(text, marks=EXTENDED_MARKS)
        if not 3 <= len(tokens) <= 260 or not any(token.label >= 3 for token in tokens):
            continue
        rows.append(
            {
                "doc_id": f"wikisource:{title}",
                "work": title,
                "author": author,
                "source": source,
                "revision": f"{SITE}/wiki/Special:PermanentLink/{revision[1]}",
                "paragraph": index,
                "split": split,
                "text": text,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("data/raw/wikisource_novels.jsonl")
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    with temp.open("w", encoding="utf8") as output, ThreadPoolExecutor(3) as pool:
        for title, author, split, pattern in WORKS:
            pages = chapters(title, pattern)
            jobs = [
                pool.submit(chapter_rows, page, title, author, split) for page in pages
            ]
            count = 0
            for job in jobs:
                for row in job.result():
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
            if not count:
                raise ValueError(f"No eligible paragraphs for {title}")
            print(
                f"{split} | {title} | {len(pages)} chapters | {count} paragraphs",
                flush=True,
            )
    temp.replace(args.out)


if __name__ == "__main__":
    main()
