"""Project-specific bounded relative log-strain head (row-vector cells)."""
import math
import torch


def symmetric(v):
    a, b, c, d, e, f = v.unbind()
    return torch.stack((a, d, e, d, b, f, e, f, c)).reshape(3, 3)


def bounded_strain(v, limit):
    if not 0 < limit < 1:
        raise ValueError('strain_limit must be between 0 and 1')
    e = symmetric(v)
    # Frobenius cap is conservative: bounds every principal log stretch.
    return e / (torch.linalg.vector_norm(e) / math.log1p(limit)).clamp_min(1.0)


def deform(lattice, strain):
    c = torch.linalg.cholesky(lattice @ lattice.T)
    return c @ torch.matrix_exp(strain) @ torch.linalg.solve_triangular(c, lattice, upper=False)


@torch.no_grad()
def target_strain(lattice, target):
    c = torch.linalg.cholesky(lattice @ lattice.T)
    x = torch.linalg.solve_triangular(c, target, upper=False)
    vals, vecs = torch.linalg.eigh(x @ x.T)
    return (vecs * (0.5 * vals.log())) @ vecs.T
