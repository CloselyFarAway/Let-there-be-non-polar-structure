"""Conditional polar-to-parent flow; original endpoint baseline stays separate.

Path time is an interpolation parameter, not physical time. Row-vector cells.
All offsets and magnitude statistics use the polar reference lattice metric;
strain describes homogeneous cell deformation separately.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .cspnet import CSPNet
from .lattice import deform, symmetric, target_strain


def center(x):
    return x - x.mean(dim=0, keepdim=True)


def species_mean(values, z):
    elements, inverse = torch.unique(z, return_inverse=True)
    return torch.stack([values[inverse == i].mean(dim=0)
                        for i in range(len(elements))])[inverse]


def noise_draw(z, lattice, rms, noise_scale=0.25, floor=0.01, generator=None):
    """Independent Cartesian draws before removing the translation gauge."""
    if not math.isfinite(noise_scale) or noise_scale < 0 or floor < 0:
        raise ValueError('invalid noise scale or floor')
    sigma = noise_scale * (rms + floor)
    cart = torch.randn((len(z), 3), dtype=lattice.dtype, device=lattice.device,
                       generator=generator) * sigma[:, None]
    return center(torch.linalg.solve(lattice.T, cart.T).T)


class Trajectory:
    """Verified path in one common basis/site order; no role inference here."""

    def __init__(self, z, frac, lattice, times):
        if z.ndim != 1 or not len(z) or z.dtype != torch.long or not ((z >= 1) & (z <= 118)).all():
            raise ValueError('invalid atomic numbers')
        n = len(z)
        k = len(times)
        if times.ndim != 1 or k < 2 or frac.shape != (k, n, 3) or lattice.shape != (k, 3, 3):
            raise ValueError('inconsistent trajectory shapes')
        if not all(torch.isfinite(x).all() for x in (frac, lattice, times)):
            raise ValueError('nonfinite trajectory')
        if times[0] != 0 or times[-1] != 1 or not (times[1:] > times[:-1]).all():
            raise ValueError('times must increase strictly from 0 to 1')
        if not (torch.linalg.det(lattice).abs() > 1e-8).all():
            raise ValueError('singular trajectory lattice')
        self.z, self.polar, self.lattice, self.times = z, frac[0], lattice[0], times
        self.offsets = frac - frac[0]
        self.offsets = self.offsets - self.offsets.mean(dim=1, keepdim=True)
        self.strains = torch.stack([target_strain(self.lattice, l) for l in lattice])
        self.strains[0].zero_()
        if not torch.isfinite(self.strains).all():
            raise ValueError('invalid relative strain')
        magnitude = (self.offsets @ self.lattice).norm(dim=-1)
        self.rms_target = species_mean(magnitude[-1].square(), z).sqrt()
        # Across all frames, not just endpoints; bound is internal displacement.
        self.max_target = torch.empty_like(self.rms_target)
        for e in z.unique():
            mask = z == e
            self.max_target[mask] = magnitude[:, mask].max()

    def at(self, t):
        """Piecewise interpolation of archived adjacent frames and derivative."""
        t = torch.as_tensor(t, dtype=self.times.dtype, device=self.times.device)
        if t.ndim != 0 or not torch.isfinite(t) or not 0 <= t <= 1:
            raise ValueError('time must be scalar in [0, 1]')
        i = int(torch.searchsorted(self.times, t, right=True).clamp(1, len(self.times)-1)) - 1
        dt = self.times[i+1] - self.times[i]
        a = (t - self.times[i]) / dt
        dx = self.offsets[i+1] - self.offsets[i]
        de = self.strains[i+1] - self.strains[i]
        return self.offsets[i] + a*dx, self.strains[i] + a*de, dx/dt, de/dt


class PolarFlow(nn.Module):
    """Shared periodic CSPNet conditioned on original polar geometry and time."""

    def __init__(self, hidden=128, layers=4, frequencies=16):
        super().__init__()
        self.backbone = CSPNet(hidden, layers, frequencies)
        self.context = nn.Sequential(nn.Linear(hidden+4, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden))
        self.magnitude = nn.Linear(hidden, 2)
        nn.init.zeros_(self.magnitude.weight)
        nn.init.constant_(self.magnitude.bias, -2.5)
        self.coord_velocity = nn.Linear(hidden, 3, bias=False)
        self.strain_velocity = nn.Linear(hidden, 6, bias=False)
        nn.init.zeros_(self.strain_velocity.weight)

    def polar_context(self, z, polar, lattice):
        return self.backbone(z, polar, lattice)

    def scales(self, h, z):
        raw = species_mean(self.magnitude(h), z)
        rms = F.softplus(raw[:, 0])
        maximum = rms + F.softplus(raw[:, 1])
        return rms, maximum

    def forward(self, z, polar, lattice, offset, strain, t, polar_h=None):
        if polar_h is None:
            polar_h = self.polar_context(z, polar, lattice)
        time = torch.as_tensor(t, device=polar.device, dtype=polar.dtype).expand(len(z), 1)
        context = self.context(torch.cat((polar_h, offset, time), dim=-1))
        h = self.backbone(z, polar + offset, deform(lattice, strain), context=context)
        return center(self.coord_velocity(h)), symmetric(self.strain_velocity(h.mean(dim=0)))

    def loss(self, path, t, noise_scale=0.25, floor=0.01, lattice_weight=1.0,
             magnitude_weight=1.0, generator=None, reconstruction_weight=0.,
             endpoint_strain_weight=0., direction_weight=0., rollout_steps=8,
             rollout_cap_factor=5., rollout_strain_limit=.30, endpoint_diagnostics=False):
        h = self.polar_context(path.z, path.polar, path.lattice)
        rms, maximum = self.scales(h, path.z)
        # Same learned, polar-only prior in training and inference.
        # Stop gradients through noise; supervise scale prediction explicitly.
        xi = noise_draw(path.z, path.lattice, rms.detach(), noise_scale, floor, generator)
        x, e, dx, de = path.at(t)
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
        noisy_x = x + (1-t)*xi
        vx, ve = self(path.z, path.polar, path.lattice, noisy_x, e, t, h)
        coordinate = ((vx - (dx-xi)) @ path.lattice).square().sum(-1).mean()
        strain = (ve - de).square().sum()
        # Equal weight per element, even for nonstoichiometric multiplicities.
        unique = path.z.unique()
        magnitude = torch.stack([((rms[path.z == a] - path.rms_target[path.z == a]).square()
                                  + (maximum[path.z == a] - path.max_target[path.z == a]).square()).mean()
                                 for a in unique]).mean()
        total = coordinate + lattice_weight*strain + magnitude_weight*magnitude
        parts = dict(coordinate=coordinate, strain=strain, magnitude=magnitude)
        if reconstruction_weight or endpoint_strain_weight or direction_weight or endpoint_diagnostics:
            pred = rollout(self, path.z, path.polar, path.lattice,
                           steps=rollout_steps, noise_scale=noise_scale, floor=floor,
                           cap_factor=rollout_cap_factor, strain_limit=rollout_strain_limit,
                           polar_h=h, initial_noise=xi, detach_caps=True)
            d = center(pred['offset']) @ path.lattice
            target = path.offsets[-1] @ path.lattice
            rec = (d-target).square().sum(-1).mean()
            end_strain = (pred['strain']-path.strains[-1]).square().sum()
            direction = directional_loss(d, target)
            total = (total + reconstruction_weight*rec
                     + endpoint_strain_weight*end_strain + direction_weight*direction)
            parts.update(reconstruction=rec, endpoint_strain=end_strain, direction=direction)
        return total, parts


def directional_loss(pred, target, floor=.01):
    """Collective + magnitude-weighted site direction; no symmetry constraint.

    Mask near-zero reference motion only. Zero predicted motion is penalized
    with a finite gradient via the prediction norm floor.
    """
    target_norm = target.norm(dim=-1)
    active = target_norm >= floor
    if not bool(active.any()):
        return pred.sum()*0.
    p, q = pred[active], target[active]
    w = target_norm[active]
    atom_cos = (p*q).sum(-1) / (p.norm(dim=-1).clamp_min(floor)*w)
    collective_cos = (p*q).sum() / (p.norm().clamp_min(floor*math.sqrt(len(p)))*q.norm())
    return .5*(1.-collective_cos.clamp(-1.,1.)) + .5*((1.-atom_cos.clamp(-1.,1.))*w).sum()/w.sum()


def bound_offset(offset, lattice, caps):
    """Centered radial bound. A common factor preserves all movement directions.

    This is deliberately a conservative numerical projection, not a space-group
    operation. If one atom exceeds its bound, the whole centered field shrinks.
    """
    offset = center(offset)
    ratio = ((offset @ lattice).norm(dim=-1) / caps.clamp_min(1e-8)).max().clamp_min(1)
    return offset / ratio, bool(ratio > 1)


def rollout(model, z, polar, lattice, steps=64, noise_scale=0.25, floor=0.01,
            cap_factor=1.5, strain_limit=0.30, generator=None, save_path=False,
            polar_h=None, initial_noise=None, detach_caps=False):
    """Differentiable Euler integration shared by training and inference.

    cap_factor=0 disables the magnitude projection for an ablation. Positive
    strain_limit is a provisional relative log-strain bound. No lattice noise.
    """
    if steps < 1 or not math.isfinite(cap_factor) or cap_factor < 0:
        raise ValueError('invalid steps/cap factor')
    if not math.isfinite(strain_limit) or not 0 < strain_limit < 1:
        raise ValueError('strain_limit must be between 0 and 1')
    h = model.polar_context(z, polar, lattice) if polar_h is None else polar_h
    rms, maximum = model.scales(h, z)
    caps = (maximum + floor) * cap_factor
    if detach_caps:
        caps = caps.detach()
    x = (noise_draw(z, lattice, rms.detach(), noise_scale, floor, generator)
         if initial_noise is None else initial_noise)
    e = lattice.new_zeros(3, 3)
    hits = 0
    strain_hits = 0
    if cap_factor:
        x, hit = bound_offset(x, lattice, caps)
        hits += int(hit)
    frames = []
    def record():
        if save_path:
            frames.append(dict(frac=(polar+x).clone(), lattice=deform(lattice,e)))
    record()
    for i in range(steps):
        vx, ve = model(z, polar, lattice, x, e, i/steps, h)
        x = center(x + vx/steps)
        e = e + ve/steps
        if cap_factor:
            x, hit = bound_offset(x, lattice, caps)
            hits += int(hit)
        ratio = (e.norm() / math.log1p(strain_limit)).clamp_min(1)
        strain_hits += int(ratio > 1)
        e = e/ratio
        if not torch.isfinite(x).all() or not torch.isfinite(e).all():
            raise FloatingPointError('nonfinite flow state')
        record()
    return dict(frac=(polar+x).remainder(1), lattice=deform(lattice,e),
                offset=x, strain=e, rms=rms, maximum=maximum, caps=caps,
                cap_hits=hits, strain_cap_hits=strain_hits, frames=frames)


@torch.no_grad()
def sample(model, z, polar, lattice, steps=64, noise_scale=.25, floor=.01,
           cap_factor=1.5, strain_limit=.30, generator=None, save_path=False):
    """Inference wrapper; old checkpoints and sampling defaults unchanged."""
    return rollout(model, z, polar, lattice, steps, noise_scale, floor,
                   cap_factor, strain_limit, generator, save_path)
