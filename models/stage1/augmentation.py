"""Project proposal: independent species-weighted noise, decaying along path."""
import torch


def augment(z, polar, parent, polar_lattice, frame, frame_lattice, t,
            noise_scale=0.25, floor_angstrom=0.01, power=1.0, rng=None):
    """All coordinates are aligned and unwrapped, same atom order/basis.
    t=0 polar, t=1 parent. frame/frame_lattice supplied by external trajectory.
    Noise is Cartesian and independent before coordinate conversion.
    No lattice perturbation. Return input and exact endpoint delta label.
    """
    if not 0 <= t <= 1 or min(noise_scale, floor_angstrom) < 0 or power <= 0:
        raise ValueError('invalid noise schedule')
    displacement = parent - polar
    displacement = (displacement - displacement.mean(dim=0)) @ polar_lattice
    magnitude2 = displacement.square().sum(dim=-1)
    weights = torch.empty_like(magnitude2)
    for element in z.unique():
        mask = z == element
        weights[mask] = magnitude2[mask].mean().sqrt()
    sigma = noise_scale * (1 - t)**power * (weights + floor_angstrom)
    noise = torch.randn(frame.shape, dtype=frame.dtype, device=frame.device, generator=rng)
    noise = noise * sigma[:, None]
    input_frac = frame + torch.linalg.solve(frame_lattice.T, noise.T).T
    return {'z': z, 'frac': input_frac, 'lattice': frame_lattice,
            'delta_target': parent - input_frac, 'sigma_angstrom': sigma}
