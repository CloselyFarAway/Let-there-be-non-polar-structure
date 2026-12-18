import unittest

from models.stage1 import extension_training_analysis as eta


def history(n_paths, budget, loss=(.5, .3, .1, .1)):
    rows, done, epoch = [], 0, 0
    while done < budget:
        epoch += 1
        k = min(n_paths, budget - done)
        done += k
        rows.append(dict(epoch=epoch, train_loss=loss[0], train_coordinate=loss[1], train_strain=loss[2],
                         train_magnitude=loss[3], optimizer_updates=done, wall_seconds=float(epoch), epoch_updates=k))
    return rows


class MatrixTest(unittest.TestCase):
    def test_54_conditions_and_pbs_index(self):
        m = eta.matrix()
        self.assertEqual(len(m), 54)
        self.assertEqual(sorted(eta.array_index(*x) for x in m), list(range(1, 55)))
        # fit.pbs: index-1 = arm*9 + fold*3 + seed
        self.assertEqual(eta.array_index('I1', 'fold_1', 42), 1)
        self.assertEqual(eta.array_index('C2', 'fold_3', 44), 54)
        self.assertEqual(eta.array_index('I2', 'fold_2', 43), 9 + 3 + 1 + 1)

    def test_expected_config_by_arm(self):
        i2 = eta.expected_config('I2', 'fold_2', 43)
        self.assertEqual(i2['provenance.train_paths'], 283)
        self.assertEqual(i2['provenance.expansion_train_paths'], 164)
        self.assertEqual(i2['settings.noise_scale'], 0.)
        self.assertEqual(i2['settings.path_kind'], 'linear')
        c2 = eta.expected_config('C2', 'fold_1', 42)
        self.assertEqual(c2['provenance.train_paths'], 118)
        self.assertEqual(c2['provenance.max_updates'], 11800)
        self.assertIsNone(c2['provenance.expansion_membership_sha256'])
        self.assertIsNone(c2['settings.path_kind'])  # legacy archive settings block
        self.assertEqual(c2['provenance.path_kind'], 'archive')
        self.assertEqual(c2['settings.noise_scale'], .25)

    def test_config_mismatch_detected(self):
        cfg = {}
        for key, value in eta.expected_config('I3', 'fold_3', 44).items():
            node = cfg
            parts = key.split('.')
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = value
        self.assertEqual(eta.config_mismatches(cfg, 'I3', 'fold_3', 44), {})
        cfg['settings']['noise_scale'] = 0.
        cfg['provenance']['max_updates'] = 11800
        self.assertEqual(set(eta.config_mismatches(cfg, 'I3', 'fold_3', 44)),
                         {'settings.noise_scale', 'provenance.max_updates'})


class HistoryTest(unittest.TestCase):
    def test_exact_and_partial_epochs(self):
        self.assertEqual(eta.history_checks(history(118, 11800), 11800, 118), [])
        rows = history(282, 11800)
        self.assertEqual((len(rows), rows[-1]['epoch_updates']), (42, 238))
        self.assertEqual(eta.history_checks(rows, 11800, 282), [])
        s = eta.history_summary(rows)
        self.assertEqual(s['history_epochs'], 42)
        self.assertEqual(s['last_epoch_updates'], 238)

    def test_budget_and_component_errors(self):
        self.assertTrue(any('budget' in b for b in eta.history_checks(history(118, 11682), 11800, 118)))
        rows = history(118, 11800)
        rows[5]['train_loss'] = .6
        self.assertTrue(any('do not sum' in b for b in eta.history_checks(rows, 11800, 118)))
        rows = history(118, 11800)
        rows[3]['train_coordinate'] = float('nan')
        self.assertTrue(any('nonfinite' in b for b in eta.history_checks(rows, 11800, 118)))

    def test_float32_rounding_tolerated(self):
        rows = history(118, 11800, loss=(.5 * (1 + 3e-8), .3, .1, .1))
        self.assertEqual(eta.history_checks(rows, 11800, 118), [])


class ExposureTest(unittest.TestCase):
    def test_epoch_shuffle_exposure(self):
        train, exp = [f's{i}' for i in range(3)], [f'r{i}' for i in range(4)]
        per = {'s0': 2, 's1': 1, 's2': 2, 'r0': 1, 'r1': 2, 'r2': 1, 'r3': 1}  # 10 updates over 7 paths
        good = dict(updates_by_source=dict(base=5, expansion=5), updates_per_path=per, paths_never_used=[])
        self.assertEqual(eta.exposure_checks(good, train, exp, 10), [])
        bad = dict(good, updates_by_source=dict(base=6, expansion=4))
        self.assertTrue(eta.exposure_checks(bad, train, exp, 10))
        skew = dict(good, updates_per_path=dict(per, s0=3, s1=0))
        self.assertTrue(any('range' in b for b in eta.exposure_checks(skew, train, exp, 10)))
        self.assertTrue(eta.exposure_checks(good, train, exp[:3], 10))


class SchedulerTest(unittest.TestCase):
    def test_parse_qstat_wrapped_lines(self):
        text = ('Job Id: 1611[].delta\n    job_state = F\n    Error_Path = delta:/a/b\n\t_fit.e1611\n'
                '    Exit_status = 0\n\nJob Id: 1611[1].delta\n    job_state = F\n    Exit_status = 0\n\n'
                'Job Id: 1611[2].delta\n    job_state = F\n    Exit_status = 271\n')
        q = eta.parse_qstat(text)
        self.assertEqual(q['parent']['exit'], 0)
        self.assertEqual(q[1], dict(job='1611', state='F', exit=0))
        self.assertEqual(q[2]['exit'], 271)

    def test_parse_time(self):
        t = ('\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03.5\n'
             '\tMaximum resident set size (kbytes): 985648\n\tExit status: 0\n')
        self.assertEqual(eta.parse_time(t), dict(elapsed_seconds=3723.5, max_rss_kb=985648, exit_status=0))
        self.assertIsNone(eta.parse_time('')['exit_status'])

    def test_band(self):
        self.assertEqual([eta.band(x) for x in (.099, .1, .299, .3)], ['low', 'medium', 'medium', 'high'])


if __name__ == '__main__':
    unittest.main()
