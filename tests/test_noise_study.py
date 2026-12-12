import math
import unittest

import torch

from models.stage1.flow import PolarFlow, Trajectory, noise_draw
from models.stage1.generation_selection import draw_seed, evaluate_generation
from models.stage1.noise_study import (CONDITIONS, calibration_row, endpoint_metrics,
                                       monte_carlo, noise_moments, reproduction_check, study_path)


class NoiseStudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        z = torch.tensor([11, 17, 17])
        f = torch.tensor([[0., 0., 0.], [.5, .5, .5], [.25, .5, 0.]])
        l = torch.tensor([[4., 0., 0.], [.3, 4.5, 0.], [0., .2, 5.]])
        end = f+torch.tensor([[.03, 0., 0.], [-.02, .01, 0.], [0., -.02, .01]])
        self.path = Trajectory(z, torch.stack([f, end]), torch.stack([l, l]), torch.tensor([0., 1.]))
        self.model = PolarFlow(hidden=8, layers=1, frequencies=2).eval()
        self.settings = dict(noise_scale=.25, floor=.01)

    def test_moments_closed_form_and_monte_carlo(self):
        sigma = torch.tensor([.1, .2, .05], dtype=torch.float64)
        raw, centered = noise_moments(sigma)
        self.assertAlmostEqual(raw, 3*float(sigma.square().mean()))
        self.assertAlmostEqual(centered, 3*(1-1/3)*float(sigma.square().mean()))
        rms = torch.tensor([.3, .1, .1])
        _, expected = noise_moments(.25*(rms+.01))
        mean, se = monte_carlo(self.path, rms, .25, .01, 4000, 7)
        self.assertLess(abs(mean-expected), 4*se)

    def test_endpoint_metrics_identity_and_invariance(self):
        q = torch.tensor([[.1, 0., 0.], [-.05, .02, 0.], [-.05, -.02, 0.]], dtype=torch.float64)
        exact = endpoint_metrics(q.clone(), q, 0.)
        self.assertAlmostEqual(exact['rmsd'], 0.)
        self.assertAlmostEqual(exact['projection'], 1.)
        self.assertAlmostEqual(exact['transverse'], 0.)
        double = endpoint_metrics(2*q, q, 0.)
        self.assertAlmostEqual(double['amplitude_ratio'], 2.)
        self.assertAlmostEqual(double['projection'], 2.)
        self.assertAlmostEqual(double['relative_rmsd'], 1.)
        p = q+torch.tensor([[0., 0., .03], [0., 0., -.01], [.01, .04, -.02]], dtype=torch.float64)
        m = endpoint_metrics(p, q, 0.)
        self.assertLess(abs(m['identity_residual']), 1e-12)
        # Global rotation of prediction and reference together changes nothing.
        c, s = math.cos(.7), math.sin(.7)
        rot = torch.tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype=torch.float64)
        r = endpoint_metrics(p@rot, q@rot, 0.)
        for k in ('rmsd', 'relative_rmsd', 'projection', 'transverse', 'cosine'):
            self.assertAlmostEqual(m[k], r[k])
        # Scaling both scales absolute errors only.
        big = endpoint_metrics(3*p, 3*q, 0.)
        self.assertAlmostEqual(big['rmsd'], 3*m['rmsd'])
        self.assertAlmostEqual(big['relative_rmsd'], m['relative_rmsd'])
        stationary = endpoint_metrics(torch.zeros_like(q), q, 0.)
        self.assertIsNone(stationary['cosine'])
        self.assertAlmostEqual(stationary['relative_rmsd'], 1.)
        negligible = endpoint_metrics(p, q*1e-4, 0.)
        self.assertIsNone(negligible['relative_rmsd'])
        self.assertIsNotNone(negligible['rmsd'])

    def test_conditions_share_standard_normal_draw(self):
        rms = torch.tensor([.3, .1, .1])
        draws = {name: noise_draw(self.path.z, self.path.lattice, rms, s, f,
                                  torch.Generator().manual_seed(draw_seed(42, 'p', 0)))
                 for name, (s, f) in CONDITIONS.items()}
        torch.testing.assert_close(draws['N1'], draws['N2']/2)
        torch.testing.assert_close(draws['N3'], draws['N2']*2)
        self.assertEqual(float(draws['N0'].abs().max()), 0.)
        # N4 differs from N2 only through the per-atom floor in sigma.
        self.assertFalse(torch.allclose(draws['N4'], draws['N2']))
        unit = noise_draw(self.path.z, self.path.lattice, rms, 1., 0.,
                          torch.Generator().manual_seed(draw_seed(42, 'p', 0)))
        torch.testing.assert_close(draws['N4'], .25*unit)

    def test_n2_reproduces_generation_selection(self):
        stored = evaluate_generation(self.model, [(dict(path_id='p1', mpid='mp-1', formula='NaCl'), self.path)],
                                     self.settings, candidates=3, steps=4)
        study = study_path(self.model, self.path, 'p1', self.settings, ['N0', 'N2', 'N4'],
                           candidates=3, steps=4)
        row = study['rows']['N2']
        s = stored['paths'][0]
        self.assertEqual(row['finite'], s['finite'])
        for a, b in (('mean_rmsd', 'mean_rmsd'), ('best_rmsd', 'best_rmsd'),
                     ('mean_strain_error', 'mean_strain_error'),
                     ('mean_pairwise_rmsd', 'mean_pairwise_rmsd'),
                     ('direction_score', 'selection_direction_score')):
            self.assertAlmostEqual(s[a], row[b], places=5)
        check = reproduction_check(stored, {'p1': row})
        self.assertEqual(check['finite_mismatch'], [])
        self.assertLess(max(check['max_abs_difference'].values()), 1e-5)
        self.assertEqual(study['rows']['N0']['computed_draws'], 1)
        self.assertEqual(study['rows']['N0']['mean_pairwise_rmsd'], 0.)
        self.assertEqual(sum(r['condition'] == 'N2' for r in study['draws']), 3)
        cal = calibration_row(self.path, study['rms'], self.settings, study, 50, 1)
        self.assertEqual(cal['actual_draws'], 3)
        self.assertLess(cal['expected_centered_noise_rms'], cal['expected_raw_noise_rms'])
        self.assertAlmostEqual(cal['noise_to_reference_ratio']**-2, cal['snr'])


if __name__ == '__main__':
    unittest.main()
