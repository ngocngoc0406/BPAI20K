"""Light causal sequence models with multi-horizon heads (PyTorch). All are strictly causal: output at step t depends only on
inputs at steps <= t (left-padded dilated convolutions, unidirectional GRU). Tested in tests/test_v4_temporal.py."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):                      # x: (B, C, T)
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    """Residual causal TCN; kernel 3, dilations 1,2,4,8 -> receptive field 31 steps (3.1 s at 10 Hz)."""
    def __init__(self, cin, hid=64, dil=(1, 2, 4, 8), drop=0.1):
        super().__init__()
        self.inp = nn.Conv1d(cin, hid, 1)
        self.blocks = nn.ModuleList([nn.Sequential(CausalConv(hid, hid, 3, d), nn.GELU(), nn.Dropout(drop)) for d in dil])

    def forward(self, x):                      # (B, T, C) -> (B, T, H)
        h = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            h = h + b(h)
        return h.transpose(1, 2)


class SeqModel(nn.Module):
    def __init__(self, cin, n_heads, kind="gru", hid=64):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(cin)
        if kind == "gru":
            self.gru = nn.GRU(cin, hid, batch_first=True)
        elif kind == "tcn":
            self.tcn = TCN(cin, hid)
        elif kind == "tcn_gru":
            self.tcn = TCN(cin, hid)
            self.gru = nn.GRU(hid, hid, batch_first=True)
        else:
            raise ValueError(kind)
        self.head = nn.Linear(hid, n_heads)

    def forward(self, x):                      # (B, T, C) -> logits (B, T, n_heads)
        h = self.norm(x)
        if self.kind in ("tcn", "tcn_gru"):
            h = self.tcn(h)
        if self.kind in ("gru", "tcn_gru"):
            h, _ = self.gru(h)
        return self.head(h)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
