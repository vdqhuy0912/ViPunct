import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from vipunct import train as training
from vipunct.data import MODES, corrupt, samples, split_data, vocabulary
from vipunct.model import ViPunctSmall
from vipunct.text import IGNORE, tokenize


def test_noise():
    row = tokenize("Khi trời mưa, tôi ở nhà. Sáng mai tôi đi học. Thật sao?")
    original = [max(0, t.label) for t in row]
    shifted = corrupt(row, "shift", random.Random(1))
    assert sorted(shifted) == sorted(original) and shifted != original
    mixed = corrupt(row, "mixed", random.Random(2))
    assert any(a and b == 0 for a, b in zip(original, mixed))
    assert any(b and a == 0 for a, b in zip(original, mixed))
    assert any(a and b and a != b for a, b in zip(original, mixed))
    assert row[-1].label == IGNORE and shifted[-1] == mixed[-1] == 0
    meta = {"config": {"overlap": 4, "max_length": 32}, "vocab": {}}
    ids, marks, y = next(samples([row], meta, random.Random(42), "random_crop"))
    assert len(ids) < len(row) and not any(marks) and y[-1] == 0


def test_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for supported in (True, False):
        monkeypatch.setattr(
            torch.cuda,
            "is_bf16_supported",
            lambda supported=supported, **kwargs: supported,
        )
        assert training.hardware("auto", "auto") == (
            torch.device("cuda"),
            "bf16" if supported else "fp16",
        )
    with pytest.raises(ValueError):
        training.hardware("cuda", "bf16")
    assert training.hardware("cpu", "auto")[1] == "fp32"
    assert [training.schedule_factor(i, 10, 2) for i in (0, 1, 2, 10)] == [0.5, 1, 1, 0]


def small_config():
    config = yaml.safe_load(Path("configs/small.yaml").read_text())
    return dict(config, hidden=32, layers=1, ffn=64, vocab_size=100)


def test_validation_batch_equivalence():
    rows = split_data("data/sample.jsonl", 42)[1]["train"]
    cfg = small_config()
    meta = {"config": cfg, "vocab": vocabulary(rows, 100), "seed": 42}
    torch.manual_seed(11)
    run = training.runner(ViPunctSmall(cfg))
    one = training.evaluate(rows, meta, run, batch_size=1)
    assert set(one) == set(MODES)
    assert one == training.evaluate(rows, meta, run, batch_size=4)


def test_resume_and_early_stop(tmp_path, monkeypatch):
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(small_config()))
    args = SimpleNamespace(
        config=config,
        out=tmp_path / "run",
        epochs=3,
        batch_size=4,
        seed=42,
        device="cpu",
        precision="auto",
        patience=1,
        data="data/sample.jsonl",
        resume=False,
        num_workers=0,
        no_tensorboard=True,
        log_every=1,
    )
    monkeypatch.setattr(
        training, "evaluate", lambda *a, **k: {"restore": {"model": {"macro_f1": 0.5}}}
    )
    training.train(args)

    def load(name):
        return torch.load(args.out / name, weights_only=True, map_location="cpu")

    expected = load("last.pt")
    assert expected["best_restore"] == 0.5
    assert (args.out / "restore" / "model.pt").exists()
    assert expected["epoch"] == 2 and load("best.pt")["epoch"] == 1
    # Simulate interruption just after epoch one, with unchanged schedule.
    (args.out / "last.pt").write_bytes((args.out / "best.pt").read_bytes())
    args.resume = True
    training.train(args)
    actual = load("last.pt")
    assert expected["scheduler"] == actual["scheduler"]
    for name, value in expected["model"].items():
        torch.testing.assert_close(value, actual["model"][name], rtol=0, atol=0)
    args.seed = 99
    with pytest.raises(ValueError, match="Resume requires"):
        training.train(args)
