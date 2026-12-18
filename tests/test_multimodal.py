"""Stage 1 multimodal: analytical toy benchmark and mathematical/software checks.

Analytical vector-field integration tests (exact posterior-weighted velocity) are kept
separate from learned-model regression tests (models/stage1/multimodal_toy.py).
"""
import math
import random
import unittest

import numpy as np
import torch

from models.stage1 import multimodal as mm
from models.stage1.deformation_metric import centered_covariance
from models.stage1.flow import noise_draw

N_TOY = 20000
EPS = 1e-3


def proportion_ok(frac, p, n):
    return abs(frac - p) <= 4 * math.sqrt(p * (1 - p) / n)


class AnalyticalToyTest(unittest.TestCase):
    """Source N(0, I), targets point masses, independent coupling, linear path."""

    def run_toy(self, means, weights, d, steps=400, seed=0, source_std=1.):
        rng = np.random.default_rng(seed)
        x0 = rng.normal(size=(N_TOY, d)) * source_std
        x1 = mm.toy_integrate(x0, means, np.asarray(weights), steps=steps, eps=EPS, source_std=source_std)
        dist = np.linalg.norm(x1[:, None, :] - (1 - EPS) * means[None], axis=-1)
        return x0, x1, dist.argmin(1), dist.min(1)

    def test_1d_two_modes(self):
        means = np.array([[-2.], [2.]])
        for w in ((.5, .5), (.7, .3)):
            _, _, k, d = self.run_toy(means, w, 1)
            self.assertTrue(proportion_ok((k == 0).mean(), w[0], N_TOY), ((k == 0).mean(), w))
            # endpoint at t = 1 - eps lies within O(eps) of the point mass
            self.assertLess(d.max(), 10 * EPS)

    def test_solver_convergence(self):
        means = np.array([[-2.], [2.]])
        rng = np.random.default_rng(1)
        x0 = rng.normal(size=(2000, 1))
        ref = mm.toy_integrate(x0, means, np.array([.7, .3]), steps=1600, eps=EPS)
        errs = [np.abs(mm.toy_integrate(x0, means, np.array([.7, .3]), steps=s, eps=EPS) - ref).max()
                for s in (100, 200, 400)]
        self.assertTrue(errs[0] >= errs[1] >= errs[2], errs)
        self.assertLess(errs[2], 1e-3)
        # same mode labels at every resolution
        lab = lambda x: (x[:, 0] > 0)
        self.assertTrue((lab(mm.toy_integrate(x0, means, np.array([.7, .3]), steps=100, eps=EPS)) == lab(ref)).all())

    def test_monotone_transport_quantile(self):
        """1D deterministic flow is monotone: mode boundary = source quantile at the weight."""
        means = np.array([[-2.], [2.]])
        x0 = np.linspace(-4, 4, 4001)[:, None]
        x1 = mm.toy_integrate(x0, means, np.array([.7, .3]), steps=400, eps=EPS)
        self.assertTrue(np.all(np.diff(x1[:, 0]) >= -1e-9))
        from scipy.stats import norm
        boundary = x0[np.argmax(x1[:, 0] > 0), 0]
        self.assertAlmostEqual(boundary, norm.ppf(.7), delta=5e-3)

    def test_3d_coordinates(self):
        n = np.array([1., 2., -1.]) / math.sqrt(6)
        means = np.stack([-2 * n, 2 * n])
        for w in ((.5, .5), (.7, .3)):
            _, _, k, d = self.run_toy(means, w, 3)
            self.assertTrue(proportion_ok((k == 0).mean(), w[0], N_TOY))
            self.assertLess(d.max(), 10 * EPS * 3)

    def test_6d_symmetric_strain(self):
        s = torch.tensor([[.03, .01, 0.], [.01, -.02, .005], [0., .005, -.01]], dtype=torch.float64)
        v = mm.strain_to_vec(s).numpy()
        means = np.stack([-v, v])
        sigma = .25 * np.linalg.norm(v) / math.sqrt(6)
        _, x1, k, d = self.run_toy(means, (.7, .3), 6, source_std=sigma)
        self.assertTrue(proportion_ok((k == 0).mean(), .7, N_TOY))
        e = mm.vec_to_strain(torch.tensor(x1))
        self.assertTrue(torch.allclose(e, e.transpose(-1, -2)))
        self.assertTrue(np.allclose(np.linalg.norm(e.numpy(), axis=(1, 2)), np.linalg.norm(x1, axis=1)))

    def test_exact_conditional_tangent(self):
        rng = np.random.default_rng(3)
        x0, x1 = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
        e0, e1 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        for t in (0., .3, .999):
            (x, e), (dx, de) = mm.conditional_target(x0, e0, x1, e1, t)
            h = 1e-6
            (xp, ep), _ = mm.conditional_target(x0, e0, x1, e1, t + h)
            self.assertTrue(np.allclose((xp - x) / h, dx, atol=1e-6))
            self.assertTrue(np.allclose((ep - e) / h, de, atol=1e-6))
        (x, e), _ = mm.conditional_target(x0, e0, x1, e1, 1.)
        self.assertTrue(np.allclose(x, x1) and np.allclose(e, e1))

    def test_posterior_velocity_is_conditional_mean(self):
        """v*(x,t) equals the Monte-Carlo mean of the conditional tangent near x."""
        means = np.array([[-2.], [2.]])
        w = np.array([.7, .3])
        rng = np.random.default_rng(4)
        n, t = 2_000_000, .5
        k = rng.choice(2, size=n, p=w)
        x0 = rng.normal(size=(n, 1))
        x1 = means[k]
        xt = (1 - t) * x0 + t * x1
        for q in (-.5, 0., .7):
            sel = np.abs(xt[:, 0] - q) < .01
            mc = (x1 - x0)[sel].mean()
            self.assertAlmostEqual(mm.toy_velocity(np.array([[q]]), t, means, w)[0, 0], mc, delta=.05)


class StrainAndNoiseTest(unittest.TestCase):
    def test_basis_orthonormal_symmetric(self):
        b = mm.strain_basis()
        gram = torch.einsum('kij,lij->kl', b, b)
        self.assertTrue(torch.allclose(gram, torch.eye(6, dtype=b.dtype)))
        self.assertTrue(torch.allclose(b, b.transpose(1, 2)))
        e = torch.randn(3, 3, dtype=torch.float64)
        e = (e + e.T) / 2
        self.assertTrue(torch.allclose(mm.vec_to_strain(mm.strain_to_vec(e)), e))
        self.assertAlmostEqual(float(mm.strain_to_vec(e).norm()), float(e.norm()), places=12)

    def test_strain_noise_covariance(self):
        g = torch.Generator().manual_seed(0)
        v = torch.stack([mm.strain_to_vec(mm.strain_noise(.02, torch.float64, 'cpu', g)) for _ in range(40000)])
        cov = (v.T @ v / len(v)).numpy()
        self.assertTrue(np.allclose(cov, .02 ** 2 * np.eye(6), atol=4 * .02 ** 2 * math.sqrt(2 / 40000) * 1.5))

    def test_coordinate_noise_covariance_and_independence(self):
        g = torch.Generator().manual_seed(1)
        z = torch.tensor([8, 8, 22, 56])
        lat = torch.eye(3, dtype=torch.float64) * 4
        rms = torch.tensor([.1, .1, .2, .05], dtype=torch.float64)
        xs, es = [], []
        for _ in range(30000):
            xs.append((noise_draw(z, lat, rms, .25, .01, g) @ lat).flatten())
            es.append(mm.strain_to_vec(mm.strain_noise(.03, torch.float64, 'cpu', g)))
        x, e = torch.stack(xs), torch.stack(es)
        cov = (x.T @ x / len(x)).numpy()
        expect = centered_covariance(.25 * (rms + .01)).numpy()
        self.assertTrue(np.allclose(cov, expect, atol=6 * expect.max() * math.sqrt(2 / len(x))))
        cross = (x.T @ e / len(x)).numpy()
        self.assertLess(np.abs(cross).max(), 5 * math.sqrt(expect.max() * .03 ** 2 / len(x)))

    def test_strain_scale_uniform_condition_then_family(self):
        e1 = np.diag([.1, 0, 0]).tolist()
        e2 = np.diag([0, .2, 0]).tolist()
        conds = [dict(families=[dict(e=e1), dict(e=e2)]), dict(families=[dict(e=e1)])]
        expect = .25 * math.sqrt(((.01 + .04) / 2 + .01) / 2 / 6)
        self.assertAlmostEqual(mm.strain_scale(conds), expect, places=12)


class SamplerTest(unittest.TestCase):
    conds = [dict(polar_condition_id='a', m0_index=1, families=[dict(family_id='a1'), dict(family_id='a2')]),
             dict(polar_condition_id='b', m0_index=0, families=[dict(family_id='b1')]),
             dict(polar_condition_id='c', m0_index=0, families=[dict(family_id=f'c{i}') for i in range(3)])]

    def test_probabilities(self):
        p = mm.sampling_probabilities(self.conds, 'M1')
        self.assertAlmostEqual(sum(p.values()), 1.)
        self.assertAlmostEqual(p[('a', 'a1')], 1 / 6)
        self.assertAlmostEqual(p[('c', 'c2')], 1 / 9)
        p0 = mm.sampling_probabilities(self.conds, 'M0')
        self.assertEqual(p0[('a', 'a1')], 0.)
        self.assertAlmostEqual(p0[('a', 'a2')], 1 / 3)

    def test_empirical_sampler(self):
        rng = random.Random(0)
        counts = {}
        n = 90000
        for _ in range(n):
            c = rng.choice(self.conds)
            k = mm.sample_family(rng, c, 'M3')
            key = (c['polar_condition_id'], c['families'][k]['family_id'])
            counts[key] = counts.get(key, 0) + 1
        for key, p in mm.sampling_probabilities(self.conds, 'M3').items():
            self.assertTrue(proportion_ok(counts.get(key, 0) / n, p, n))
        rng = random.Random(0)
        self.assertTrue(all(mm.sample_family(rng, self.conds[0], 'M0') == 1 for _ in range(20)))


class ModelTest(unittest.TestCase):
    def condition(self):
        z = torch.tensor([56, 22, 8, 8, 8])
        polar = torch.tensor([[0, 0, 0], [.5, .5, .52], [.5, .5, -.01], [.5, 0, .485], [0, .5, .485]],
                             dtype=torch.float64)
        lat = torch.diag(torch.tensor([4., 4., 4.04], dtype=torch.float64))
        u = torch.tensor([[0, 0, .004], [0, 0, -.016], [0, 0, .014], [0, 0, .019], [0, 0, .019]], dtype=torch.float64)
        u = u - u.mean(0)
        mode = dict(global_=torch.zeros(1, 7, dtype=torch.float64), site=torch.zeros(5, 2, dtype=torch.float64))
        fam = dict(u=u, e=torch.diag(torch.tensor([.005, .005, -.005], dtype=torch.float64)), mode=dict(
            **{'global': mode['global_']}, site=mode['site']))
        return dict(z=z, polar=polar, lattice=lat, families=[fam], m0_index=0), fam

    def test_magnitude_targets(self):
        c, fam = self.condition()
        fam2 = dict(u=2 * fam['u'])
        rms, mx = mm.magnitude_targets(c['z'], [fam, fam2], c['lattice'])
        mag = (fam['u'] @ c['lattice']).norm(dim=-1)
        self.assertAlmostEqual(float(rms[1]), float(math.sqrt((mag[1] ** 2 + 4 * mag[1] ** 2) / 2)), places=10)
        self.assertAlmostEqual(float(mx[2]), float(2 * mag[2:].max()), places=10)

    def test_losses_and_rollout_all_arms(self):
        torch.manual_seed(0)
        c, fam = self.condition()
        scales = (torch.full((5,), .05, dtype=torch.float64), torch.full((5,), .1, dtype=torch.float64))
        for arm in mm.ARMS:
            model = mm.build_flow(arm, 7, 2, hidden=16, layers=1, frequencies=4).double()
            g = torch.Generator().manual_seed(0)
            loss, parts = mm.flow_loss(model, arm, c, fam, .4, scales, .01, g)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            out = mm.rollout(model, arm, c, scales, .01, torch.Generator().manual_seed(1),
                             mode=fam['mode'], steps=4)
            self.assertTrue(torch.isfinite(out['offset']).all())
            self.assertAlmostEqual(float(out['offset'].mean(0).abs().max()), 0., places=12)
            self.assertTrue(torch.allclose(out['strain'], out['strain'].T))

    def test_m3_requires_descriptor(self):
        c, fam = self.condition()
        model = mm.build_flow('M3', 7, 2, hidden=16, layers=1, frequencies=4).double()
        with self.assertRaises(ValueError):
            model(c['z'], c['polar'], c['lattice'], fam['u'], fam['e'], .5)

    def test_target_reconstruction(self):
        """polar + U and deform(lattice, E) reproduce the endpoint used to build (U, E)."""
        from models.stage1.lattice import deform, target_strain
        c, fam = self.condition()
        target_lat = deform(c['lattice'], fam['e'])
        self.assertTrue(torch.allclose(target_strain(c['lattice'], target_lat), fam['e'], atol=1e-10))


class DescriptorTest(unittest.TestCase):
    def test_descriptor_uses_no_reference_geometry(self):
        """Same polar input + same H -> identical descriptor for different parent geometries."""
        import warnings
        warnings.filterwarnings('ignore')
        from tests.test_parent_verifier import perovskite, POLAR
        from data_pipeline import parent_verifier as pv
        from models.stage1.mode_descriptor import descriptor
        polar = perovskite(**POLAR)
        outs = []
        for a in (4.02, 4.05):
            rec = {}
            arr = pv.verify_pair(polar, perovskite(a, a), rec)
            outs.append(descriptor(arr['species'], arr['frac'][0], arr['lattice'][0], arr['polar_ops'],
                                   arr['parent_ops'], rec['polar_sg'], rec['parent_sg']))
        self.assertEqual(outs[0]['global_'], outs[1]['global_'])
        self.assertEqual(outs[0]['site'], outs[1]['site'])
        self.assertEqual(outs[0]['key'], outs[1]['key'])
        self.assertEqual(outs[0]['flags'], [])
        rec = {}
        arr = pv.verify_pair(polar, perovskite(4.0, 4.04), rec)          # P4/mmm: different family
        tet = descriptor(arr['species'], arr['frac'][0], arr['lattice'][0], arr['polar_ops'], arr['parent_ops'],
                         rec['polar_sg'], rec['parent_sg'])
        self.assertNotEqual(tet['key'], outs[0]['key'])
        self.assertEqual(len(tet['global_']), len(outs[0]['global_']))
        self.assertEqual(len(tet['site']), 5)


if __name__ == '__main__':
    unittest.main()
