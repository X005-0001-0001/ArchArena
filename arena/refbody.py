"""Reference baseline body: an 11-layer hand-written Transformer.

This is the ONLY source of truth for the baseline number. Everything that
needs the baseline imports from here, so the reported PPL cannot drift:

  baseline.py   trains it and writes data/baseline.json
  shadow.py     wraps it as a fake submission to smoke-test the pipeline

Body contract (all submissions obey it):
  forward(h: [B, T, 128]) -> [B, T, 128]
`h` already has token + positional embeddings added; the body may only
transform the sequence causally (position t sees tokens <= t).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask[None, None], float("-inf"))
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class Block(nn.Module):
    def __init__(self, d, n_head, ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, n_head)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class Body(nn.Module):
    def __init__(self, d=128, n_layer=11, n_head=4, ff=720):
        super().__init__()
        self.blocks = nn.ModuleList([Block(d, n_head, ff) for _ in range(n_layer)])

    def forward(self, h):
        for b in self.blocks:
            h = b(h)
        return h


def build_body(d_model=128, context_len=256, budget=None):
    return Body(d_model)


if __name__ == "__main__":
    b = Body()
    print("body params:", sum(p.numel() for p in b.parameters()))
    h = torch.randn(2, 256, 128)
    print("out:", tuple(b(h).shape))
