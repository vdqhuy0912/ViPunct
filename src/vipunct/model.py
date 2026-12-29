import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, hidden, heads, ffn, dropout):
        super().__init__()
        self.heads = heads
        self.dim = hidden // heads
        self.norm1 = nn.LayerNorm(hidden)
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.proj = nn.Linear(hidden, hidden)
        self.drop = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn, hidden),
        )

    def forward(self, x, mask):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, n, 3, self.heads, self.dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scores = (q @ k.transpose(-2, -1)) * self.dim**-0.5
        weights = scores.masked_fill(mask, -1e4).softmax(-1)
        y = (self.drop(weights) @ v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.ff(x))


class ViPunctSmall(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["hidden"]
        self.word = nn.Embedding(cfg["vocab_size"], d, padding_idx=0)
        self.pos = nn.Embedding(cfg["max_length"], d)
        self.punct = nn.Embedding(3, d) if cfg["punct_embedding"] else None
        self.blocks = nn.ModuleList(
            Block(d, cfg["heads"], cfg["ffn"], cfg["dropout"])
            for _ in range(cfg["layers"])
        )
        self.norm = nn.LayerNorm(d)
        self.end = nn.Parameter(torch.zeros(1, 1, d)) if cfg["gap"] else None
        self.head = nn.Sequential(
            nn.Linear(d * 2 if cfg["gap"] else d, 128), nn.GELU(), nn.Linear(128, 3)
        )

    def forward(self, ids, marks):
        pad = ids.eq(0)
        h = self.word(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        if self.punct is not None:
            h = h + self.punct(marks)
        for block in self.blocks:
            h = block(h, pad[:, None, None, :])
        h = self.norm(h)
        if self.end is not None:
            nxt = torch.where(pad[:, 1:, None], self.end, h[:, 1:])
            h = torch.cat(
                (h, torch.cat((nxt, self.end.expand(h.size(0), 1, -1)), 1)), 2
            )
        return self.head(h)
