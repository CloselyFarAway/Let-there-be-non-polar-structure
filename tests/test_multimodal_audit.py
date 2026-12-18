import math
import unittest

import numpy as np
import torch

from models.stage1 import multimodal as mm
from models.stage1.multimodal_audit import Analytic, sqerr


def synthetic(strains):
    n = 4
    g = torch.Generator().manual_seed(0)
    lat = torch.diag(torch.tensor([4., 5., 6.]))
    fams = []
    for k, s in enumerate(strains):
        u = torch.randn(n, 3, generator=g) * .02
        u = u - u.mean(0)
        e = torch.eye(3) * s
        mode = {'global': torch.tensor([[float(k)]]), 'site': torch.zeros(n, 1)}
        fams.append(dict(family_id=f'F{k}', u=u, e=e, mode=mode, category='bcs_generated_candidate'))
    return dict(polar_condition_id='x', z=torch.tensor([8, 8, 22, 22]), lattice=lat, m0_index=0, families=fams)


class AnalyticVelocity(unittest.TestCase):
    def draw(self, c, arm, k, t, sigma_e=.01, seed=1):
        g = torch.Generator().manual_seed(seed)
        rms = torch.full((4,), .05)
        x0 = mm.noise_draw(c['z'], c['lattice'], rms, mm.ALPHA, mm.FLOOR, g)
        e0 = mm.strain_noise(sigma_e, torch.float32, 'cpu', g) if arm == 'M2' else torch.zeros(3, 3)
        f = c['families'][k]
        (x, e), (dx, de) = mm.conditional_target(x0, e0, f['u'], f['e'], t)
        return rms, x, e, dx, de

    def test_single_reference_optimal_equals_tangent(self):
        c = synthetic([.01, .02])
        rms, x, e, dx, de = self.draw(c, 'M0', 0, .4)
        vx, ve, w = Analytic(c, rms, 'M0', 0.).velocity(x, e, .4, 0)
        self.assertAlmostEqual(float(w[0]), 1., places=12)
        self.assertLess(sum(sqerr(vx, ve, dx.double(), de.double(), c['lattice'].double())), 1e-9)

    def test_deterministic_strain_reveals_family(self):
        # M1: zero strain noise, distinct strains -> posterior is a point mass for t > 0
        c = synthetic([.01, .02, .03])
        rms, x, e, dx, de = self.draw(c, 'M1', 1, .3)
        vx, ve, w = Analytic(c, rms, 'M1', 0.).velocity(x, e, .3, 1)
        self.assertAlmostEqual(float(w[1]), 1., places=9)
        self.assertLess(sum(sqerr(vx, ve, dx.double(), de.double(), c['lattice'].double())), 1e-9)

    def test_equal_strain_families_mix_by_coordinates(self):
        c = synthetic([.01, .01])
        rms, x, e, dx, de = self.draw(c, 'M1', 0, .05)
        _, _, w = Analytic(c, rms, 'M1', 0.).velocity(x, e, .05, 0)
        self.assertTrue(0 < float(w[1]) < 1)
        self.assertAlmostEqual(float(w.sum()), 1., places=12)

    def test_m2_strain_noise_makes_early_time_ambiguous(self):
        c = synthetic([.01, .011])
        rms, x, e, dx, de = self.draw(c, 'M2', 0, .02, sigma_e=.05)
        _, _, w = Analytic(c, rms, 'M2', .05).velocity(x, e, .02, 0)
        self.assertGreater(float(w.min()), .05)

    def test_m3_restricts_to_conditioned_descriptor(self):
        c = synthetic([.01, .01])
        rms, x, e, dx, de = self.draw(c, 'M3', 1, .05)
        _, _, w = Analytic(c, rms, 'M3', 0.).velocity(x, e, .05, 1)
        self.assertAlmostEqual(float(w[1]), 1., places=12)

    def test_decomposition_matches_monte_carlo(self):
        # E|v - T|^2 = E|v - v*|^2 + E|v* - T|^2 for an arbitrary field v (here v = 0)
        c = synthetic([.01, .01])
        an = Analytic(c, torch.full((4,), .05), 'M1', 0.)
        raw = apx = irr = 0.
        n = 400
        for s in range(n):
            k = s % 2
            rms, x, e, dx, de = self.draw(c, 'M1', k, .3, seed=s)
            vx, ve, _ = an.velocity(x, e, .3, k)
            z = torch.zeros_like(vx)
            L = c['lattice'].double()
            raw += sum(sqerr(z, z[:3, :3] * 0, dx.double(), de.double(), L)) / n
            apx += sum(sqerr(z, z[:3, :3] * 0, vx, ve, L)) / n
            irr += sum(sqerr(vx, ve, dx.double(), de.double(), L)) / n
        self.assertLess(abs(raw - apx - irr) / raw, .05)


if __name__ == '__main__':
    unittest.main()
