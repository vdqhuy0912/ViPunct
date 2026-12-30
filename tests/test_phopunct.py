from types import SimpleNamespace

import pytest

from vipunct.text import IGNORE, tokenize


def test_bamibert_spaces_and_chunk_alignment(monkeypatch):
    pytest.importorskip("torchcrf")
    pytest.importorskip("transformers")
    from vipunct import phopunct

    # Byte-level BPE assigns different IDs to the same syllable after a space.
    vocab = {"xin": [4], " chào": [5, 6], " bạn": [7], "bạn": [8], " ơi": [9]}
    tokenizer = SimpleNamespace(
        bos_token_id=0,
        pad_token_id=1,
        eos_token_id=2,
        unk_token_id=3,
        encode=lambda text, add_special_tokens: vocab[text],
    )
    monkeypatch.setattr(phopunct, "MAX_SUBWORDS", 5)
    row = tokenize("Xin chào, bạn ơi.")
    assert list(phopunct.Alignment(tokenizer).chunks(row)) == [
        ([0, 4, 5, 6, 2], [1, 2], [0, 1]),
        ([0, 8, 9, 2], [1, 2], [2, 3]),
    ]
    row = tokenize("Xin chào! bạn ơi.")
    assert row[1].label == IGNORE
    assert phopunct.Alignment(tokenizer).examples([row]) == [
        ([0, 4, 5, 6, 2], [1], [0]),
        ([0, 8, 9, 2], [1, 2], [0, 2]),
    ]
