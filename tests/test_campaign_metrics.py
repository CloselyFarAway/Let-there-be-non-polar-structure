import math
import unittest

import numpy as np
import torch

from models.stage1 import crystal_validity as cv
from models.stage1 import skill
from models.stage1.flow import PolarFlow, Trajectory
from models.stage1.noise_study import study_path


def rows(path_id, r, errors, band='low', group='g'):
    return [dict(path_id=path_id, reference_rms=r, rmsd=e, band=band, group=group) for e in errors]


class SkillTests(unittest.TestCase):
    def test_definitions_and_identity(self):
        t = skill.path_terms(rows('a', .2, [.1, .3]) + rows('b', .4, [.4, .4]))
        self.assertAlmostEqual(skill.path_skill(t['a']), 1-((.01+.09)/2)/.04)
        self.assertAlmostEqual(skill.path_skill(t['b']), 0.)            # identity predictor
        ros = skill.ratio_of_sums(t.values())
        self.assertAlmostEqual(ros, 1-(.05+.16)/(.04+.16))
        # Ratio of sums = r^2-weighted mean of path skills.
        w = {k: v['r2'] for k, v in t.items()}
        self.assertAlmostEqual(ros, sum(w[k]*skill.path_skill(v) for k, v in t.items())/sum(w.values()))
        perfect = skill.path_terms(rows('c', .3, [0., 0.]))
        self.assertEqual(skill.ratio_of_sums(perfect.values()), 1.)

    def test_scale_duplication_and_near_zero(self):
        base = rows('a', .2, [.1, .3]) + rows('b', .5, [.2])
        t = skill.path_terms(base)
        scaled = skill.path_terms([dict(r, reference_rms=3*r['reference_rms'], rmsd=3*r['rmsd']) for r in base])
        self.assertAlmostEqual(skill.ratio_of_sums(t.values()), skill.ratio_of_sums(scaled.values()))
        dup = list(t.values())*3
        self.assertAlmostEqual(skill.ratio_of_sums(t.values()), skill.ratio_of_sums(dup))
        # Duplicating candidates within a path does not change E_k.
        t2 = skill.path_terms(rows('a', .2, [.1, .3, .1, .3]) + rows('b', .5, [.2]))
        self.assertAlmostEqual(skill.ratio_of_sums(t.values()), skill.ratio_of_sums(t2.values()))
        tiny = skill.path_terms(base + rows('z', .001, [.5]))
        self.assertFalse(tiny['z']['eligible'])
        self.assertAlmostEqual(skill.ratio_of_sums(tiny.values()), skill.ratio_of_sums(t.values()))
        s = skill.summarize(tiny.values())
        self.assertEqual(s['excluded_near_zero'], 1)
        self.assertIsNone(skill.ratio_of_sums(skill.path_terms(rows('z', .001, [.5])).values()))

    def test_failed_candidates_are_reported_not_scored(self):
        t = skill.path_terms(rows('a', .2, [.1, None, '']))
        self.assertEqual((t['a']['attempts'], t['a']['finite']), (3, 1))
        self.assertAlmostEqual(skill.path_skill(t['a']), 1-.01/.04)
        none = skill.path_terms(rows('b', .2, [None]))
        self.assertFalse(none['b']['eligible'])

    def test_continuity_and_bootstrap(self):
        a = skill.ratio_of_sums(skill.path_terms(rows('a', .2, [.1])).values())
        b = skill.ratio_of_sums(skill.path_terms(rows('a', .2, [.1+1e-9])).values())
        self.assertLess(abs(a-b), 1e-7)
        terms = list(skill.path_terms(rows('a', .2, [.1], group='1') + rows('b', .3, [.3], group='2')
                                      + rows('c', .4, [.2], group='3')).values())
        ci = skill.cluster_bootstrap(terms, skill.ratio_of_sums, draws=200)
        self.assertLessEqual(ci['low'], skill.ratio_of_sums(terms))
        self.assertGreaterEqual(ci['high'], skill.ratio_of_sums(terms))


class CrystalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a = 5.64
        cls.rocksalt = cv.to_structure([11]*4+[17]*4,
                                       [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                                        [.5, .5, .5], [.5, 0, 0], [0, .5, 0], [0, 0, .5]], np.eye(3)*a)
        cls.zincblende = cv.to_structure([30]*4+[16]*4,
                                         [[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                                          [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]], np.eye(3)*5.41)
        # Rocksalt with Na shifted along z: polar (4mm).
        frac = cls.rocksalt.frac_coords.copy()
        frac[:4, 2] += .03
        cls.polar = cv.to_structure([11]*4+[17]*4, frac, np.eye(3)*a)
        cls.match = cv.matchers()

    def test_nonpolar_is_not_centrosymmetric(self):
        r = cv.symmetry(self.rocksalt, .01)
        z = cv.symmetry(self.zincblende, .01)
        p = cv.symmetry(self.polar, .01)
        self.assertEqual((r['point_group'], r['polar'], r['centrosymmetric']), ('m-3m', False, True))
        self.assertEqual((z['point_group'], z['polar'], z['centrosymmetric']), ('-43m', False, False))
        self.assertEqual((p['polar'], p['centrosymmetric']), (True, False))
        # A loose tolerance can erase the small polar distortion: recorded per symprec.
        self.assertFalse(cv.symmetry(self.polar, .5)['polar'])

    def test_evaluate_validity_recovery_and_keys(self):
        refsym = cv.reference_symmetry(self.polar, self.rocksalt)
        rec = cv.evaluate(self.rocksalt.copy(), self.polar, self.rocksalt, refsym, self.match)
        self.assertTrue(rec['geometry_valid'])
        self.assertTrue(rec['valid_nonpolar_0p01'])
        self.assertTrue(rec['full_recovery_0p01'])
        self.assertFalse(rec['reference_distinct_nonpolar_0p01'])
        stay = cv.evaluate(self.polar.copy(), self.polar, self.rocksalt, refsym, self.match)
        self.assertFalse(stay['valid_nonpolar_0p01'])
        self.assertFalse(stay['full_recovery_0p01'])                   # matcher hit alone is not recovery
        self.assertEqual(set(rec), set(cv.failed()))
        self.assertIn(cv.input_match_control(self.polar, self.rocksalt, self.match)['input_matches_reference_scaled'],
                      (True, False))

    def test_geometry_overlap_and_uniqueness(self):
        frac = self.rocksalt.frac_coords.copy()
        frac[4] = frac[0]+.01                                          # Cl on top of Na
        bad = cv.to_structure([11]*4+[17]*4, frac, np.eye(3)*5.64)
        g = cv.geometry(bad, self.rocksalt)
        self.assertTrue(g['overlap'])
        self.assertFalse(g['geometry_valid'])
        self.assertEqual(cv.unique_count([self.rocksalt, self.rocksalt.copy()], [225, 225], self.match['scaled']), 1)
        # scale=False still tolerates length changes within ltol=0.2: 5% shrink is a duplicate,
        # 30% shrink is distinct. Scaled matching ignores both.
        for factor, unscaled in ((.95, 1), (.7, 2)):
            small = cv.to_structure([11]*4+[17]*4, self.rocksalt.frac_coords, np.eye(3)*5.64*factor)
            self.assertEqual(cv.unique_count([self.rocksalt, small], [225, 225], self.match['scaled']), 1)
            self.assertEqual(cv.unique_count([self.rocksalt, small], [225, 225], self.match['unscaled']), unscaled)
        self.assertEqual(cv.unique_count([self.rocksalt, self.rocksalt.copy()], [225, 221], self.match['scaled']), 2)


class StateCaptureTests(unittest.TestCase):
    def test_states_do_not_change_draws_and_n0_is_single(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        z = torch.tensor([11, 17])
        f = torch.tensor([[0., 0., 0.], [.5, .5, .5]])
        l = torch.eye(3)*4
        path = Trajectory(z, torch.stack([f, f+torch.tensor([[.02, 0., 0.], [-.02, 0., 0.]])]),
                          torch.stack([l, l]), torch.tensor([0., 1.]))
        model = PolarFlow(hidden=8, layers=1, frequencies=2).eval()
        settings = dict(noise_scale=.25, floor=.01)
        plain = study_path(model, path, 'p', settings, ['N0', 'N1', 'N2'], candidates=3, steps=4)
        full = study_path(model, path, 'p', settings, ['N0', 'N1', 'N2'], candidates=3, steps=4,
                          keep_states=True, keep_history=True)
        self.assertEqual(plain['draws'], full['draws'])
        self.assertEqual(plain['rows'], full['rows'])
        self.assertEqual(sum(r['condition'] == 'N0' for r in full['draws']), 1)
        s = full['states'][-1]
        self.assertEqual(tuple(s['history_offset'].shape), (5, 2, 3))
        self.assertTrue(torch.equal(s['history_offset'][-1], s['offset']))
        self.assertTrue(torch.equal(s['history_strain'][-1], s['strain']))
        # Same standard normal across N1 and N2 for the same candidate (before projection).
        n1 = [x for r, x in zip(full['draws'], full['states']) if r['condition'] == 'N1']
        n2 = [x for r, x in zip(full['draws'], full['states']) if r['condition'] == 'N2']
        for a, b in zip(n1, n2):
            torch.testing.assert_close(2*a['initial_noise'], b['initial_noise'])
        self.assertTrue(math.isfinite(full['draws'][0]['rmsd']))


if __name__ == '__main__':
    unittest.main()
