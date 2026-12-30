import random
from pathlib import Path

import torch
import yaml

from vipunct.data import corrupt, samples, split_data, vocabulary
from vipunct.model import ViPunctSmall
from vipunct.text import tokenize
from vipunct.train import batch, metrics

torch.set_num_threads(2)
cfg = yaml.safe_load(Path("configs/small.yaml").read_text())


def test_padding():
    model = ViPunctSmall(cfg).eval()
    ids = torch.tensor([[1, 2, 3], [3, 4, 0]])
    out = model(ids, ids % 3)
    assert out.shape == (2, 3, 3)
    torch.testing.assert_close(out[1, :2], model(ids[1:, :2], ids[1:, :2] % 3)[0])


def test_data():
    ids, rows = split_data("data/sample.jsonl", 42)
    assert len(set().union(*ids.values())) == 12
    assert ids == split_data("data/sample.jsonl", 42)[0]
    meta = {"vocab": vocabulary(rows["train"], 16000), "config": cfg}
    data = list(samples(rows["train"], meta, random.Random(12), "restore"))
    assert all(not any(m) for _, m, _ in data)
    assert corrupt(tokenize("A, B."), "swap", random.Random(1)) != [1, 2]
    assert metrics([0, 1, 2], [0, 1, 2])["macro_f1"] == 1


def test_overfit():
    torch.manual_seed(10)
    model = ViPunctSmall(
        dict(cfg, hidden=32, layers=1, ffn=64, vocab_size=20, dropout=0.0)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    x, m, y = batch([([1, 2, 3], [0, 0, 0], [0, 1, 2]), ([4, 3], [1, 0], [0, 2])])
    for _ in range(25):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x, m).transpose(1, 2), y)
        loss.backward()
        opt.step()
    assert loss.item() < 0.01


def test_export(tmp_path):
    from vipunct.runtime import export, ort_runner
    from vipunct.train import runner

    config = dict(cfg, hidden=32, layers=1, ffn=64, vocab_size=20, dropout=0.0)
    model = ViPunctSmall(config).eval()
    torch.save(model.state_dict(), tmp_path / "model.pt")
    export(tmp_path, {"config": config}, 2)
    fp = ort_runner(tmp_path / "model.onnx", 2)
    quant = ort_runner(tmp_path / "model.int8.onnx", 2)
    for n in [1, 8, 256]:
        ids = [1] * n
        marks = [0] * n
        assert fp(ids, marks) == runner(model)(ids, marks)
        assert len(quant(ids, marks)) == n


def test_latency_excludes_warmup(monkeypatch):
    from types import SimpleNamespace

    from vipunct import runtime

    ticks = iter([0, 100, 101, 102, 105])
    monkeypatch.setattr(runtime, "perf_counter_ns", lambda: next(ticks) * 1_000_000)
    inputs = []
    args = SimpleNamespace(threads=2, lengths=[4], warmup=1, runs=2)
    report = runtime.measure_latency(inputs.append, args, "test", "test")
    assert inputs == ["hôm nay trời đẹp"] * 3
    assert report["latency_ms"][4] == {"p50": 2.0, "p95": 2.9, "p99": 2.98}
