"""Adapted from CrystalFlow CSPNet (Luo 2024) / DiffCSP (Jiao 2023).
MIT notices: licenses/CrystalFlow-DiffCSP-MIT.txt. See docs/PROVENANCE.md.
Dense single-cell implementation; no flow/time or species generation head.
"""
import math
import torch
from torch import nn


class CSPLayer(nn.Module):
    def __init__(self, hidden, edge_dim):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.edge = nn.Sequential(nn.Linear(2 * hidden + edge_dim, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.node = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())

    def forward(self, h, geometry):
        n = len(h)
        q = self.norm(h)
        messages = self.edge(torch.cat((q[:, None].expand(n, n, -1),
                                        q[None, :].expand(n, n, -1), geometry), -1))
        return h + self.node(torch.cat((q, messages.mean(dim=1)), -1))


class CSPNet(nn.Module):
    def __init__(self, hidden=128, layers=4, frequencies=16):
        super().__init__()
        self.embedding = nn.Embedding(119, hidden)
        self.register_buffer('frequencies', 2 * math.pi * torch.arange(1, frequencies + 1))
        self.layers = nn.ModuleList(CSPLayer(hidden, 6 * frequencies + 9) for _ in range(layers))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, z, frac, lattice, context=None):
        # Row-vector convention: Cartesian = fractional @ lattice.
        diff = (frac[None, :, :] - frac[:, None, :]).remainder(1.0)
        phase = (diff[..., None] * self.frequencies).flatten(-2)
        metric = (lattice @ lattice.T).flatten().expand(len(z), len(z), 9)
        geometry = torch.cat((phase.sin(), phase.cos(), metric), -1)
        h = self.embedding(z)
        if context is not None:
            h = h + context
        for layer in self.layers:
            h = layer(h, geometry)
        return self.norm(h)
