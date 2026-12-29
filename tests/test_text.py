import pytest

from vipunct.runtime import predict
from vipunct.text import IGNORE, render, tokenize, windows


@pytest.mark.parametrize(
    "text",
    [
        "",
        "  ",
        "Xin chào,\nViệt Nam.",
        "Tôi,đi.bộ",
        "Giá 1.234,56 đồng.",
        "TP.HCM, 02/10/2026. 3.14",
        "Email a.b@abc.com, trang https://a.vn/x.y.",
        "Thật ư?! “Đúng rồi...”",
        "tôi  đã đi.\n",
        "a... b,, c",
        "TS. An ở Mỹ.",
    ],
)
def test_roundtrip(text):
    row = tokenize(text)
    assert render(text, row, [t.label for t in row]) == text


def test_fix():
    text = "Nếu trời mưa. tôi sẽ, ở nhà"
    assert (
        render(text, tokenize(text), [0, 0, 1, 0, 0, 0, 2])
        == "Nếu trời mưa, tôi sẽ ở nhà."
    )


def test_protected():
    text = "3,5 1.000 12/10/2026 a.b@abc.com https://a.vn TS. Mỹ... Gì?"
    row = tokenize(text)
    assert len(row) == 8
    assert [t.label for t in row[-3:]] == [IGNORE] * 3
    assert render(text, row, [0] * len(row)) == text


@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 448, 449, 512, 1024])
def test_windows(n):
    positions = []
    for a, b, l, r in windows(n, 256, 64):
        assert a <= l < r <= b <= n and b - a <= 256
        positions.extend(range(l, r))
    assert positions == list(range(n))
    meta = {"config": {"max_length": 256, "overlap": 64}, "vocab": {}}
    text = " ".join(["xin"] * n)
    assert predict(text, meta, lambda ids, m: [0] * (len(ids) - 1) + [2]) == text + (
        "." if n else ""
    )
