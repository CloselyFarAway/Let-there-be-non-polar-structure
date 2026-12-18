import math
import unittest

import numpy as np

from models.stage1 import extension_direction_analysis as eda


def row(arm, seed, pid, group, e2, r=.2, oracle=.5, x=0., best=None, band='high'):
    return dict(arm=arm, seed=seed, fold='fold_1', path_id=pid, group=group, band=band, condition='N0',
                reference_rms=r, mean_e2=e2, best_e2=best if best is not None else e2, mean_oracle_skill=oracle,
                mean_cosine=x)


class OracleTest(unittest.TestCase):
    def test_oracle_definition(self):
        self.assertEqual(eda.oracle_skill(.2, .6, True), .36)
        self.assertEqual(eda.oracle_skill(.2, -.4, True), 0.)
        self.assertEqual(eda.oracle_skill(.2, None, True), 0.)  # stationary prediction
        self.assertIsNone(eda.oracle_skill(0., .5, True))       # zero reference
        self.assertIsNone(eda.oracle_skill(.2, .5, False))      # failed draw

    def test_oracle_bounds_actual_skill(self):
        # Rescaling along p: best skill is cos^2 >= any actual skill 1 - |p - q|^2/|q|^2 of that direction.
        rng = np.random.default_rng(0)
        for _ in range(200):
            q, p = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
            c = float(np.sum(p * q) / np.linalg.norm(p) / np.linalg.norm(q))
            actual = 1 - np.sum((p - q) ** 2) / np.sum(q * q)
            self.assertLessEqual(actual, eda.oracle_skill(1., c, True) + 1e-12)
            s = max(0., float(np.sum(p * q) / np.sum(p * p)))
            self.assertAlmostEqual(1 - np.sum((s * p - q) ** 2) / np.sum(q * q), eda.oracle_skill(1., c, True))

    def test_bias_dispersion_decomposition(self):
        rng = np.random.default_rng(1)
        q = rng.normal(size=(4, 3))
        v = [rng.normal(size=(4, 3)) for _ in range(10)]
        b2, d2 = eda.bias_dispersion(v, q)
        e2 = np.mean([np.mean(np.sum((p - q) ** 2, -1)) for p in v])
        self.assertAlmostEqual(b2 + d2, e2)
        self.assertEqual(eda.bias_dispersion([v[0]], q)[1], 0.)


class RatioTest(unittest.TestCase):
    def test_ratio_value_supports(self):
        rows = [row('I1', 42, 'a', 'g1', .01, r=.1, oracle=.5), row('I1', 42, 'b', 'g2', .04, r=.2, oracle=.25),
                row('I1', 42, 'c', 'g3', 0., r=0., oracle=None)]
        self.assertAlmostEqual(eda.ratio_value(rows, 'ros_all')[0], 1 - .05 / .05)
        self.assertAlmostEqual(eda.ratio_value(rows, 'oracle_ros_positive')[0], (.01 * .5 + .04 * .25) / .05)
        self.assertEqual(eda.ratio_value(rows, 'oracle_ros_positive')[1], 2)
        self.assertEqual(eda.ratio_value(rows, 'ros_all')[1], 3)


class ContrastTest(unittest.TestCase):
    def units(self):
        u = {a: {} for a in ('I1', 'I2', 'I3', 'I4')}
        base = {'I1': .02, 'I2': .01, 'I3': .03, 'I4': .015}
        for s in (42, 43):
            for i in range(6):
                for a in u:
                    u[a][(s, f'p{i}')] = row(a, s, f'p{i}', f'g{i // 2}', base[a] * (1 + .1 * i), r=.2,
                                             oracle={'I1': .3, 'I2': .5, 'I3': .2, 'I4': .45}[a],
                                             x={'I1': .1, 'I2': .4, 'I3': 0., 'I4': .2}[a])
        return u

    def test_mean_metric_and_interaction(self):
        u = self.units()
        res = eda.contrast(u, {'I2': 1, 'I1': -1}, 'mean_cosine')
        self.assertAlmostEqual(res['estimate'], .3)
        self.assertEqual((res['units'], res['groups']), (12, 3))
        self.assertAlmostEqual(res['ci_low'], .3); self.assertAlmostEqual(res['ci_high'], .3)
        inter = eda.contrast(u, eda.CONTRASTS['data_x_noise'][0], 'mean_cosine')
        self.assertAlmostEqual(inter['estimate'], (.2 - 0.) - (.4 - .1))

    def test_ratio_metric_recomputed_per_arm(self):
        u = self.units()
        res = eda.contrast(u, {'I2': 1, 'I1': -1}, 'ros_all')
        rows = lambda a: list(u[a].values())
        expect = eda.ratio_value(rows('I2'), 'ros_all')[0] - eda.ratio_value(rows('I1'), 'ros_all')[0]
        self.assertAlmostEqual(res['estimate'], expect)
        self.assertAlmostEqual(res['arm_values']['I2'], eda.ratio_value(rows('I2'), 'ros_all')[0])
        o = eda.contrast(u, {'I2': 1, 'I1': -1}, 'oracle_ros_positive')
        self.assertAlmostEqual(o['estimate'], .2)
        self.assertLessEqual(res['ci_low'], res['estimate']); self.assertGreaterEqual(res['ci_high'], res['estimate'])

    def test_unmatched_or_missing_units_are_dropped(self):
        u = self.units()
        del u['I1'][(42, 'p0')]
        u['I2'][(43, 'p5')]['mean_cosine'] = None
        res = eda.contrast(u, {'I2': 1, 'I1': -1}, 'mean_cosine')
        self.assertEqual(res['units'], 10)

    def test_group_mismatch_raises(self):
        u = self.units()
        u['I1'][(42, 'p0')]['group'] = 'other'
        with self.assertRaises(ValueError):
            eda.contrast(u, {'I2': 1, 'I1': -1}, 'mean_cosine')

    def test_contrast_weights_sum_to_zero(self):
        for w, _, _ in eda.CONTRASTS.values():
            self.assertEqual(sum(w.values()), 0)


class NamesTest(unittest.TestCase):
    def test_parse_run_dir(self):
        self.assertEqual(eda.parse_run_dir('I4_fold_2_s43_held_out'), ('I4', 'fold_2', 43))
        self.assertEqual(eda.parse_run_dir('C2_fold_3_s42'), ('C2', 'fold_3', 42))
        with self.assertRaises(ValueError):
            eda.parse_run_dir('B_fold_1_D_held_out')

    def test_expected_generation_counts(self):
        n0 = 178 * len(eda.ARMS) * 3
        nk = 178 * len(eda.STOCHASTIC) * 3 * 10 * 2
        self.assertEqual((n0, nk), (eda.EXPECTED_DRAWS['N0'], eda.EXPECTED_DRAWS['N1+N2']))


if __name__ == '__main__':
    unittest.main()
