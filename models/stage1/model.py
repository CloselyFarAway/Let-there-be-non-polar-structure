"""Supervised endpoint reconstruction, not a flow or a physical trajectory."""
import torch
from torch import nn
from .cspnet import CSPNet
from .lattice import bounded_strain, deform, target_strain


class Stage1(nn.Module):
    def __init__(self, hidden=128, layers=4, frequencies=16, strain_limit=0.10, num_candidates=1):
        super().__init__()
        self.backbone = CSPNet(hidden, layers, frequencies)
        self.coord_head = nn.Linear(hidden, 3, bias=False)
        self.lattice_head = nn.Linear(hidden, 6, bias=False)
        self.strain_limit = strain_limit  # provisional; calibrate using train seeds
        if num_candidates < 1:
            raise ValueError('num_candidates must be positive')
        self.num_candidates = num_candidates
        self.extra_coord_heads = nn.ModuleList(nn.Linear(hidden, 3, bias=False)
                                              for _ in range(num_candidates - 1))
        self.extra_lattice_heads = nn.ModuleList(nn.Linear(hidden, 6, bias=False)
                                                for _ in range(num_candidates - 1))
        for head in (self.lattice_head, *self.extra_lattice_heads):
            nn.init.zeros_(head.weight)

    def forward(self, z, frac, lattice):
        return self.candidates(z, frac, lattice)[0]

    def candidates(self, z, frac, lattice):
        h = self.backbone(z, frac, lattice)
        return [self._decode(h, frac, lattice, c, l) for c, l in
                zip((self.coord_head, *self.extra_coord_heads),
                    (self.lattice_head, *self.extra_lattice_heads))]

    def _decode(self, h, frac, lattice, coord_head, lattice_head):
        delta = coord_head(h)
        # Global translation is a gauge freedom; use centered displacements.
        delta = delta - delta.mean(dim=0)
        strain = bounded_strain(lattice_head(h.mean(dim=0)), self.strain_limit)
        return {'delta': delta, 'frac': (frac + delta).remainder(1.0),
                'lattice': deform(lattice, strain), 'strain': strain}


def endpoint_loss(pred, delta_target, lattice, target_lattice, lattice_weight=1.0):
    # Aligned, unwrapped fractional displacement target, not componentwise MIC.
    target = delta_target - delta_target.mean(dim=0)
    error = (pred['delta'] - target) @ target_lattice
    coord = error.square().sum(dim=-1).mean()  # Angstrom^2
    strain = (pred['strain'] - target_strain(lattice, target_lattice)).square().sum()
    return coord + lattice_weight * strain, {'coordinate': coord, 'strain': strain}


def matched_loss(predictions, targets, lattice, lattice_weight=1.0):
    """Assign distinct heads to all reference parents of a shared polar input."""
    from scipy.optimize import linear_sum_assignment

    if not targets or len(predictions) < len(targets):
        raise ValueError('Need at least one candidate head per reference parent')
    matrix = torch.stack([torch.stack([
        endpoint_loss(pred, delta, lattice, target_lattice, lattice_weight)[0]
        for pred in predictions]) for delta, target_lattice in targets])
    rows, cols = linear_sum_assignment(matrix.detach().cpu().numpy())
    return matrix[rows.tolist(), cols.tolist()].mean(), cols.tolist()
