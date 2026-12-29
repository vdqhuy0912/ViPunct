import json

from vipunct.build_wiki import paragraph, save, select, signatures
from vipunct.data import split_data
from vipunct.text import tokenize

A = "Khi mùa mưa bắt đầu, những hàng cây trong sân trường lại xanh tốt và các bạn nhỏ thường đợi nhau ở cổng trường."
B = "Vào những buổi chiều đẹp trời, chúng tôi đi bộ dọc theo con đường nhỏ để ngắm những đám mây trên đỉnh núi."
C = "Sau khi nhận được thông báo của thư viện, tôi đã mang sách đến trả vào buổi sáng và mượn thêm hai cuốn mới."


def test_filters():
    assert paragraph(A)[0] == A
    for line in [
        "",
        A[:-1],
        A + " https://example.org.",
        A + " The book is open.",
        A + " Sải cánh rất dài.",
    ]:
        assert paragraph(line) is None
    assert signatures(tokenize(A)) & signatures(tokenize("Ngày mai, " + A.lower()))


def test_build(tmp_path):
    pages = [{"id": i, "url": "example", "text": t} for i, t in enumerate([A, B, C, A])]
    rows = select(pages, 10, 42)
    assert len(rows) == 3
    assert rows == select(pages, 10, 42)
    stats = save(rows, tmp_path, 42)
    ids, data = split_data(tmp_path / "corpus.jsonl", 42)
    for name, docs in ids.items():
        row = json.loads((tmp_path / f"{name}.jsonl").read_text())
        assert docs == [row["doc_id"]]
        assert len(data[name]) == stats["splits"][name]["paragraphs"] == 1
