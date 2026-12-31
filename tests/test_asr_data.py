import json

from vipunct.build_asr import build, clean
from vipunct.text import ASR_MARKS, IGNORE, tokenize


def test_asr_protected_and_normalized():
    text = clean("Bây giờ là 12:30 ? Đúng rồi! Bạn chắc chứ?!")
    assert text == "bây giờ là 12:30? đúng rồi. bạn chắc chứ?!"
    row = tokenize(text, marks=ASR_MARKS)
    assert row[3].key == "12:30"
    assert row[3].label == 3
    assert row[5].label == 2
    assert row[-1].label == IGNORE
    assert tokenize(text)[3].label == IGNORE


def test_asr_build_without_weak_questions(tmp_path):
    for split in ("dev", "test", "train"):
        rows = [
            {"doc_id": split, "corpus": "wiki", "text": f"Bạn đã đọc {split} chưa?"}
        ]
        if split == "train":
            rows.append(
                {
                    "doc_id": "duplicate",
                    "corpus": "wiki",
                    "text": "Bạn đã đọc dev chưa.",
                }
            )
        (tmp_path / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    (tmp_path / "vi_chat.json").write_text("[]")
    out = tmp_path / "result"
    build(tmp_path, tmp_path, out, weak=False)
    row = json.loads((out / "train.jsonl").read_text())
    assert row["input"] == "bạn đã đọc train chưa"
    assert row["labels"] == [0, 0, 0, 0, 3]
