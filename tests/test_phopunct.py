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


def test_cpu_benchmark_sources(tmp_path, monkeypatch, capsys):
    import json
    import sys

    pytest.importorskip("torchcrf")
    transformers = pytest.importorskip("transformers")
    from vipunct import phopunct

    tokenizer = SimpleNamespace(
        bos_token_id=0,
        pad_token_id=1,
        eos_token_id=2,
        unk_token_id=3,
        encode=lambda text, add_special_tokens: [4],
    )
    monkeypatch.setattr(
        phopunct.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer
    )
    config = transformers.RobertaConfig(
        vocab_size=5,
        hidden_size=8,
        num_attention_heads=1,
        num_hidden_layers=1,
        intermediate_size=16,
    )
    encoder = phopunct.AutoModel.from_config(config, add_pooling_layer=False)
    options = {"add_pooling_layer": False}
    monkeypatch.setattr(phopunct, "pretrained_encoder", lambda name: (encoder, options))
    config.save_pretrained(tmp_path)
    (tmp_path / "run.json").write_text(
        json.dumps({"backbone": "tiny", "encoder_options": options})
    )
    phopunct.torch.save(phopunct.PhoPunct(encoder).state_dict(), tmp_path / "best.pt")
    monkeypatch.setattr(phopunct, "MAX_SUBWORDS", 5)
    for flag, value in [("--backbone", "tiny"), ("--out", str(tmp_path))]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "phopunct",
                "benchmark",
                flag,
                value,
                "--warmup",
                "1",
                "--runs",
                "2",
                "--lengths",
                "4",
            ],
        )
        phopunct.main()
        result = json.loads(capsys.readouterr().out)
        assert result["device"] == "cpu"
        assert result["window_lengths"] == {"4": [5, 3]}
        assert result["checkpoint"] == (
            str(tmp_path / "best.pt") if flag == "--out" else None
        )
        assert result["latency_ms"]["4"]["p99"] > 0
