"""A gated causal-convolution body: no attention at all.

This exists to demonstrate the point of the benchmark -- the answer space is not
"Transformer variants". A body with zero attention, zero recurrence and zero
state can still be a serious language model.

The block is a gated depthwise causal convolution (the ConvNeXt / Mamba-style
primitive without the SSM) plus a SwiGLU-style gated MLP. Everything is causal by
construction: a convolution with a left-only kernel cannot look ahead.

NOTE: this file is an *example*, not a tuned submission. It is not expected to
beat the reference. It exists to show that a completely different family is
legal and to give a starting point.

Parameter budget: the referee hard-rejects anything outside
[2_700_000, 2_900_000] `nn.Parameter`. This configuration is 2,791,872.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCausalConvBlock(nn.Module):
    """Depthwise causal conv + SwiGLU gated MLP, pre-norm, residual."""

    def __init__(self, d=128, kernel=5, inner=800):
        super().__init__()
        # depthwise: each channel convolved independently, left-padded only
        self.conv = nn.Conv1d(d, d, kernel, groups=d)
        self.conv_pad = kernel - 1
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

        self.w_in = nn.Linear(d, 2 * inner)   # gate + value
        self.w_out = nn.Linear(inner, d)

    def forward(self, x):
        # --- causal depthwise conv ---
        z = self.ln1(x).transpose(1, 2)              # [B, C, T]
        z = F.pad(z, (self.conv_pad, 0))             # left pad only => causal
        z = self.conv(z).transpose(1, 2)             # [B, T, C]
        x = x + z

        # --- SwiGLU gated MLP ---
        g, v = self.w_in(self.ln2(x)).chunk(2, dim=-1)
        x = x + self.w_out(F.silu(g) * v)
        return x


class Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([GatedCausalConvBlock() for _ in range(9)])

    def forward(self, h):
        for b in self.blocks:
            h = b(h)
        return h
