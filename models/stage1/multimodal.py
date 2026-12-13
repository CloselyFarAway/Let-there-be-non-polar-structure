"""Stage 1 multimodal CFM: terminal mixtures over verified parent families.

Arms (identical backbone, V1 velocity regression, endpoint-linear paths, no extra losses):
  M0  one frozen reference per polar condition (source-priority rule), coordinate noise
  M1  uniform family per condition, independent coupling, coordinate noise only
  M2  as M1 plus symmetric-strain source noise (orthonormal 6-d representation)
  M3  as M1, velocity field conditioned on the oracle mode descriptor (diagnostic only)

Noise convention (unchanged from Stage 1): per-site Cartesian isotropic sigma_i =
alpha * (rms_s(i) + floor), rms_s the frozen estimator's species RMS (Angstrom),
alpha 0.25, floor 0.01 A added to the RMS *before* scaling; drawn independently per
site and Cartesian axis, mapped to fractional coordinates and centered (translation
gauge). Strain (M2 only): E0 = sum_k eps_k B_k, eps_k ~ N(0, sigma_e^2) iid, B_k a
Frobenius-orthonormal basis of symmetric 3x3 matrices, sigma_e = alpha * s_E,
s_E^2 = E_c E_f ||E_ref||_F^2 / 6 over training conditions c (uniform) and their
families f (uniform), no floor. Coordinate and strain draws are independent.
Conditional path (independent coupling): X_t = (1-t) X0 + t X1, tangent X1 - X0,
for both coordinates and strain (strain X0 = 0 outside M2).
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cspnet import CSPNet
from .flow import PolarFlow, center, flow_step, noise_draw, species_mean
from .lattice import deform

ARMS = ('M0', 'M1', 'M2', 'M3')
ALPHA = .25
FLOOR = .01


# ---------------------------------------------------------------- symmetric strain basis

def strain_basis(dtype=torch.float64):
    """Six Frobenius-orthonormal symmetric 3x3 matrices."""
    b = []
    for i in range(3):
        m = torch.zeros(3, 3, dtype=dtype)
        m[i, i] = 1.
        b.append(m)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        m = torch.zeros(3, 3, dtype=dtype)
        m[i, j] = m[j, i] = 1 / math.sqrt(2)
        b.append(m)
    return torch.stack(b)


def strain_to_vec(e):
    return torch.einsum('kij,...ij->...k', strain_basis(e.dtype).to(e.device), e)


def vec_to_strain(v):
    return torch.einsum('...k,kij->...ij', v, strain_basis(v.dtype).to(v.device))


def strain_noise(sigma_e, dtype, device, generator=None):
    v = torch.randn(6, dtype=dtype, device=device, generator=generator) * sigma_e
    return vec_to_strain(v)


def strain_scale(conditions, alpha=ALPHA):
    """sigma_e from training conditions only: uniform condition, then uniform family."""
    per = [np.mean([float(np.sum(np.asarray(f['e']) ** 2)) for f in c['families']]) for c in conditions]
    return alpha * math.sqrt(float(np.mean(per)) / 6.)


# ---------------------------------------------------------------- conditional path

def conditional_target(x0, e0, x1, e1, t):
    """Independent coupling, endpoint-linear: state and exact tangent."""
    return ((1 - t) * x0 + t * x1, (1 - t) * e0 + t * e1), (x1 - x0, e1 - e0)


# ---------------------------------------------------------------- samplers

def sample_family(rng, condition, arm):
    """Index of the family used for one update (M0: frozen reference)."""
    if arm == 'M0':
        return condition['m0_index']
    return rng.randrange(len(condition['families']))


def sampling_probabilities(conditions, arm):
    """Exact per-(condition, family) probability of the update sampler."""
    out = {}
    for c in conditions:
        n = len(c['families'])
        for k, f in enumerate(c['families']):
            p = (1. if k == c['m0_index'] else 0.) if arm == 'M0' else 1. / n
            out[(c['polar_condition_id'], f['family_id'])] = p / len(conditions)
    return out


# ---------------------------------------------------------------- models

class MagnitudeEstimator(nn.Module):
    """Polar-only species RMS / max estimator (existing CSPNet + magnitude-head design)."""

    def __init__(self, hidden=128, layers=4, frequencies=16):
        super().__init__()
        self.backbone = CSPNet(hidden, layers, frequencies)
        self.magnitude = nn.Linear(hidden, 2)
        nn.init.zeros_(self.magnitude.weight)
        nn.init.constant_(self.magnitude.bias, -2.5)

    def forward(self, z, polar, lattice):
        raw = species_mean(self.magnitude(self.backbone(z, polar, lattice)), z)
        rms = F.softplus(raw[:, 0])
        return rms, rms + F.softplus(raw[:, 1])

    def loss(self, c):
        rms, maximum = self(c['z'], c['polar'], c['lattice'])
        z = c['z']
        return torch.stack([((rms[z == a] - c['rms_target'][z == a]).square()
                             + (maximum[z == a] - c['max_target'][z == a]).square()).mean()
                            for a in z.unique()]).mean()


def magnitude_targets(z, families, lattice):
    """RMS: sqrt of the mean over families of squared species RMS; max: max over families."""
    rms2, mx = [], []
    for f in families:
        mag = (f['u'] @ lattice).norm(dim=-1)
        rms2.append(species_mean(mag.square(), z))
        m = torch.empty_like(mag)
        for a in z.unique():
            m[z == a] = mag[z == a].max()
        mx.append(m)
    return torch.stack(rms2).mean(0).sqrt(), torch.stack(mx).max(0).values


class ModeFlow(PolarFlow):
    """PolarFlow whose context also receives the oracle mode descriptor (M3)."""

    def __init__(self, descriptor_dim, site_dim, hidden=128, layers=4, frequencies=16):
        super().__init__(hidden, layers, frequencies)
        self.descriptor_dim, self.site_dim = descriptor_dim, site_dim
        self.context = nn.Sequential(nn.Linear(hidden + 4 + descriptor_dim + site_dim, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden))

    def forward(self, z, polar, lattice, offset, strain, t, polar_h=None, mode=None):
        if mode is None:
            raise ValueError('ModeFlow requires an oracle mode descriptor')
        if polar_h is None:
            polar_h = self.polar_context(z, polar, lattice)
        time = torch.as_tensor(t, device=polar.device, dtype=polar.dtype).expand(len(z), 1)
        g = mode['global'].to(polar.dtype).expand(len(z), -1)
        context = self.context(torch.cat((polar_h, offset, time, g, mode['site'].to(polar.dtype)), dim=-1))
        h = self.backbone(z, polar + offset, deform(lattice, strain), context=context)
        from .lattice import symmetric
        return center(self.coord_velocity(h)), symmetric(self.strain_velocity(h.mean(dim=0)))


def build_flow(arm, descriptor_dim=0, site_dim=0, **config):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    return ModeFlow(descriptor_dim, site_dim, **config) if arm == 'M3' else PolarFlow(**config)


# ---------------------------------------------------------------- loss and rollout

def flow_loss(model, arm, c, family, t, scales, sigma_e, generator, alpha=ALPHA, floor=FLOOR):
    """V1 velocity regression for one (condition, family, t); no magnitude/aux terms."""
    rms, _ = scales
    x0 = noise_draw(c['z'], c['lattice'], rms, alpha, floor, generator)
    e0 = (strain_noise(sigma_e, c['lattice'].dtype, c['lattice'].device, generator) if arm == 'M2'
          else c['lattice'].new_zeros(3, 3))
    (x, e), (dx, de) = conditional_target(x0, e0, family['u'], family['e'], t)
    h = model.polar_context(c['z'], c['polar'], c['lattice'])
    kw = dict(mode=family['mode']) if arm == 'M3' else {}
    vx, ve = model(c['z'], c['polar'], c['lattice'], x, e, t, h, **kw)
    coordinate = ((vx - dx) @ c['lattice']).square().sum(-1).mean()
    strain = (ve - de).square().sum()
    return coordinate + strain, dict(coordinate=coordinate, strain=strain)


@torch.no_grad()
def rollout(model, arm, c, scales, sigma_e, generator=None, mode=None, steps=64, alpha=ALPHA, floor=FLOOR,
            cap_factor=5., strain_limit=.30, initial=None):
    """Euler integration with the existing projection; caps from the frozen estimator."""
    rms, maximum = scales
    caps = (maximum + floor) * cap_factor
    if initial is None:
        x = noise_draw(c['z'], c['lattice'], rms, alpha, floor, generator)
        e = (strain_noise(sigma_e, c['lattice'].dtype, c['lattice'].device, generator) if arm == 'M2'
             else c['lattice'].new_zeros(3, 3))
    else:
        x, e = initial
    from .flow import bound_offset
    x, _ = bound_offset(x, c['lattice'], caps)
    h = model.polar_context(c['z'], c['polar'], c['lattice'])
    kw = dict(mode=mode) if arm == 'M3' else {}

    def field(u, s, t):
        return model(c['z'], c['polar'], c['lattice'], u, s, t, h, **kw)
    hits = strain_hits = 0
    for i in range(steps):
        (x, e), _, hit, sh = flow_step(field, (x, e), i, steps, c['lattice'], caps, strain_limit)
        hits += int(hit)
        strain_hits += int(sh)
    return dict(offset=x, strain=e, cap_hits=hits, strain_cap_hits=strain_hits)


# ---------------------------------------------------------------- analytical toy

def toy_velocity(x, t, means, weights, source_std=1.):
    """Posterior-weighted optimal marginal velocity for point-mass targets, linear path,
    independent Gaussian source N(0, source_std^2 I). x: (n, d); means: (k, d)."""
    s = (1 - t) * source_std
    d2 = ((x[:, None, :] - t * means[None]) ** 2).sum(-1)
    logw = np.log(weights)[None] - d2 / (2 * s * s)
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(axis=1, keepdims=True)
    # E[x1 - x0 | x_t, k] = (m_k - x_t) / (1 - t)
    return np.einsum('nk,nkd->nd', w, means[None] - x[:, None, :]) / (1 - t)


def toy_integrate(x0, means, weights, steps=400, eps=1e-3, source_std=1., method='rk4'):
    """Integrate dx/dt = v*(x,t) on [0, 1-eps] (singular point-mass endpoint)."""
    x, t1 = x0.copy(), 1 - eps
    h = t1 / steps
    for i in range(steps):
        t = i * h
        if method == 'euler':
            x = x + h * toy_velocity(x, t, means, weights, source_std)
            continue
        k1 = toy_velocity(x, t, means, weights, source_std)
        k2 = toy_velocity(x + h / 2 * k1, t + h / 2, means, weights, source_std)
        k3 = toy_velocity(x + h / 2 * k2, t + h / 2, means, weights, source_std)
        k4 = toy_velocity(x + h * k3, t + h, means, weights, source_std)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
