"""Supervised endpoint reconstruction, not a flow or a physical trajectory."""
import torch
from torch import nn
from .cspnet import CSPNet
from .lattice import bounded_strain, deform, target_strain


class Stage1(nn.Module):
    def __init__(self, hidden=128, layers=4, frequencies=16, strain_limit=0.10):
        super().__init__()
        self.backbone = CSPNet(hidden, layers, frequencies)
        self.coord_head = nn.Linear(hidden, 3, bias=False)
        self.lattice_head = nn.Linear(hidden, 6, bias=False)
        self.strain_limit = strain_limit  # provisional; calibrate using train seeds
        nn.init.zeros_(self.lattice_head.weight)

    def forward(self, z, frac, lattice):
        h = self.backbone(z, frac, lattice)
        delta = self.coord_head(h)
        # Global translation is a gauge freedom; use centered displacements.
        delta = delta - delta.mean(dim=0)
        strain = bounded_strain(self.lattice_head(h.mean(dim=0)), self.strain_limit)
        return {'delta': delta, 'frac': (frac + delta).remainder(1.0),
                'lattice': deform(lattice, strain), 'strain': strain}


def endpoint_loss(pred, delta_target, lattice, target_lattice, lattice_weight=1.0):
    # Aligned, unwrapped fractional displacement target, not componentwise MIC.
    target = delta_target - delta_target.mean(dim=0)
    error = (pred['delta'] - target) @ target_lattice
    coord = error.square().sum(dim=-1).mean()  # Angstrom^2
    strain = (pred['strain'] - target_strain(lattice, target_lattice)).square().sum()
    return coord + lattice_weight * strain, {'coordinate': coord, 'strain': strain}
