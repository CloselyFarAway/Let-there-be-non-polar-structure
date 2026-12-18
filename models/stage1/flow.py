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


def noise_draw(z, lattice, rms, noise_scale=0.25, floor=0.01, generator=None, prior_kind='species'):
    """Independent Cartesian draws before removing the translation gauge."""
    if not math.isfinite(noise_scale) or noise_scale < 0 or floor < 0:
        raise ValueError('invalid noise scale or floor')
    sigma = noise_scale * (rms + floor)
    if prior_kind == 'uniform':
        sigma = sigma.square().mean().sqrt().expand_as(sigma)
    elif prior_kind != 'species':
        raise ValueError('unknown prior kind')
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


def conditional_state(path, t, xi, sigma_min=0., path_kind='archive'):
    """Exact state and tangent in the fixed centered deformation chart."""
    if not math.isfinite(sigma_min) or not 0 <= sigma_min < 1:
        raise ValueError('sigma_min must be in [0,1)')
    t = torch.as_tensor(t, dtype=path.lattice.dtype, device=path.lattice.device)
    if t.ndim != 0 or not torch.isfinite(t) or not 0 <= t <= 1:
        raise ValueError('invalid flow time')
    if path_kind == 'archive':
        x,e,dx,de = path.at(t)
    elif path_kind == 'linear':
        dx,de = path.offsets[-1],path.strains[-1]
        x,e = t*dx,t*de
    else:
        raise ValueError('unknown path kind')
    # Preserve legacy arithmetic exactly at sigma_min=0.
    sigma = 1-t if sigma_min == 0 else 1-(1-sigma_min)*t
    u = dx-xi if sigma_min == 0 else dx-(1-sigma_min)*xi
    return (x+sigma*xi,e),(u,de)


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
             rollout_cap_factor=5., rollout_strain_limit=.30, endpoint_diagnostics=False,
             sigma_min=0., path_kind='archive', prior_kind='species'):
        h = self.polar_context(path.z, path.polar, path.lattice)
        rms, maximum = self.scales(h, path.z)
        # Same learned, polar-only prior in training and inference.
        # Stop gradients through noise; supervise scale prediction explicitly.
        if sigma_min and (reconstruction_weight or endpoint_strain_weight or direction_weight):
            raise ValueError('positive terminal noise is restricted to V1 objective in this pilot')
        xi = noise_draw(path.z, path.lattice, rms.detach(), noise_scale, floor, generator, prior_kind)
        (noisy_x,e),(dx,de) = conditional_state(path,t,xi,sigma_min,path_kind)
        t = torch.as_tensor(t, device=noisy_x.device, dtype=noisy_x.dtype)
        vx, ve = self(path.z, path.polar, path.lattice, noisy_x, e, t, h)
        coordinate = ((vx - dx) @ path.lattice).square().sum(-1).mean()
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


def flow_step(field, state, i, steps, lattice, caps=None, strain_limit=.30, solver='euler'):
    """One deterministic absolute-time map; projection only after a full step.

    Euler division/centering/projection order matches the original rollout.
    Higher-order stages are not projected; projected methods are different
    discrete algorithms, not formal convergence orders of a smooth ODE.
    Returns (post_state, pre_projection_state, coord_hit, strain_hit).
    """
    x,e = state
    t = i/steps
    a,b = field(x,e,t)
    if solver == 'euler':
        raw = x+a/steps,e+b/steps
    elif solver == 'heun':
        c,d = field(x+a/steps,e+b/steps,(i+1)/steps)
        raw = x+(a+c)/(2*steps),e+(b+d)/(2*steps)
    elif solver == 'rk4':
        c,d = field(x+a/(2*steps),e+b/(2*steps),(i+.5)/steps)
        f,g = field(x+c/(2*steps),e+d/(2*steps),(i+.5)/steps)
        j,k = field(x+f/steps,e+g/steps,(i+1)/steps)
        raw = x+(a+2*c+2*f+j)/(6*steps),e+(b+2*d+2*g+k)/(6*steps)
    else:
        raise ValueError('unknown solver')
    if not all(bool(torch.isfinite(v).all()) for v in raw):
        raise FloatingPointError('nonfinite pre-projection flow state')
    x,e = center(raw[0]),raw[1]
    hit = False
    if caps is not None:
        x,hit = bound_offset(x,lattice,caps)
    sh = False
    if strain_limit is not None:
        ratio = (e.norm()/math.log1p(strain_limit)).clamp_min(1)
        sh = bool(ratio > 1)
        e = e/ratio
    if not torch.isfinite(x).all() or not torch.isfinite(e).all():
        raise FloatingPointError('nonfinite flow state')
    return (x,e),raw,hit,sh


def rollout(model, z, polar, lattice, steps=64, noise_scale=0.25, floor=0.01,
            cap_factor=1.5, strain_limit=0.30, generator=None, save_path=False,
            polar_h=None, initial_noise=None, detach_caps=False, prior_kind='species',
            solver='euler'):
    """Differentiable Euler integration shared by training and inference.

    cap_factor=0 disables the magnitude projection for an ablation. Positive
    strain_limit is a provisional relative log-strain bound. No lattice noise.
    """
    if steps < 1 or not math.isfinite(cap_factor) or cap_factor < 0:
        raise ValueError('invalid steps/cap factor')
    if strain_limit is not None and (not math.isfinite(strain_limit) or not 0 < strain_limit < 1):
        raise ValueError('strain_limit must be between 0 and 1 or None')
    h = model.polar_context(z, polar, lattice) if polar_h is None else polar_h
    rms, maximum = model.scales(h, z)
    caps = (maximum + floor) * cap_factor
    if detach_caps:
        caps = caps.detach()
    x = (noise_draw(z, lattice, rms.detach(), noise_scale, floor, generator, prior_kind)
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
            # offset/strain are the exact (U, E) states; frac/lattice kept for existing readers.
            frames.append(dict(frac=(polar+x).clone(), lattice=deform(lattice,e),
                               offset=x.clone(), strain=e.clone()))
    record()
    def field(u,s,t):
        return model(z,polar,lattice,u,s,t,h)
    for i in range(steps):
        (x,e),_,hit,sh = flow_step(field,(x,e),i,steps,lattice,
                                   caps if cap_factor else None,strain_limit,solver)
        hits += int(hit)
        strain_hits += int(sh)
        record()
    return dict(frac=(polar+x).remainder(1), lattice=deform(lattice,e),
                offset=x, strain=e, rms=rms, maximum=maximum, caps=caps,
                cap_hits=hits, strain_cap_hits=strain_hits, frames=frames)


@torch.no_grad()
def sample(model, z, polar, lattice, steps=64, noise_scale=.25, floor=.01,
           cap_factor=1.5, strain_limit=.30, generator=None, save_path=False,
           prior_kind='species', solver='euler'):
    """Inference wrapper; old checkpoints and sampling defaults unchanged."""
    return rollout(model, z, polar, lattice, steps, noise_scale, floor,
                   cap_factor, strain_limit, generator, save_path, prior_kind=prior_kind, solver=solver)
