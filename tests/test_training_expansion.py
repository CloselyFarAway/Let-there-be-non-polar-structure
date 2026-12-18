"""Stage 1 Extension fixed-budget options: linear path, exact update budget,
frozen training-only expansion membership. Legacy behaviour is covered by
tests/test_grouped_folds.py and must stay unchanged."""
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import torch

from models.stage1 import train_flow
from models.stage1.flow import PolarFlow
from models.stage1.grouped_folds import fold_cohort
from models.stage1.train_flow import load_paths, train_epoch
from tests.test_grouped_folds import Fixture

SMALL = ['--threads', '1', '--hidden', '8', '--layers', '1', '--frequencies', '2']
V1 = dict(noise_scale=.25, floor=.01, lattice_weight=1., magnitude_weight=1.)


def extra_record(pid, formula, z, d, mpid=None):
    s = d/4.
    lat = [[4.2, 0., 0.], [0., 4.2, 0.], [0., 0., 4.2]]
    return dict(path_id=pid, mpid=mpid or 'mp-x'+pid, formula=formula, frame_ids=[pid+'-0', pid+'-1'],
                times=[0., 1.], z=z, frac=[[[0., 0., 0.], [.5, .5, .5]], [[s, 0., 0.], [.5-s, .5, .5]]],
                lattice=[lat, lat], source='test_expansion')


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fx = Fixture(self.root)
        self.extra = self.root/'extra.json'
        self.extra.write_text(json.dumps(dict(trajectories=[
            extra_record('r1', 'Rb1I1', [37, 53], .4), extra_record('r2', 'Cs1I1', [55, 53], .25),
            extra_record('r3', 'Na1Cl1', [11, 17], .3)])))          # same composition as the Smidt fixture
        self.membership = self.root/'membership.json'
        self.spec = dict(schema='stage1_training_expansion/v1', path_kind='linear',
                         provenance=dict(base_paths_sha256=self.digest(self.fx.paths),
                                         fold_manifest_sha256=self.digest(self.fx.folds),
                                         extra_paths_sha256=self.digest(self.extra)),
                         folds={f: dict(train=['r1', 'r2'],
                                        excluded=[dict(path_id='r3', reason='composition overlaps Smidt')])
                                for f in ('fold_1', 'fold_2', 'fold_3')})
        self.write_membership()

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def write_membership(self):
        self.membership.write_text(json.dumps(self.spec))

    def run_main(self, out, *extra):
        argv = ['train_flow', '--paths', str(self.fx.paths), '--out', str(out), *SMALL, *extra]
        with mock.patch.object(sys, 'argv', argv):
            train_flow.main()

    def fixed(self, fold='fold_2', seed='7'):
        return ['--fold-manifest', str(self.fx.folds), '--fold', fold, '--fold-model', 'D', '--seed', seed]

    def expansion(self):
        return ['--expansion-membership', str(self.membership), '--expansion-paths', str(self.extra)]

    def base_train(self, fold='fold_2'):
        return fold_cohort(self.fx.folds, fold, 'D', load_paths(self.fx.paths), self.fx.paths)[0]

    def manual(self, train, settings, budget, seed=7):
        torch.manual_seed(seed)
        model = PolarFlow(hidden=8, layers=1, frequencies=2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
        done = 0
        while done < budget:
            step = min(len(train), budget-done)
            train_epoch(model, train, settings, rng, gen, opt, limit=step if step < len(train) else None)
            done += step
        return model

    def assert_same_model(self, model, out):
        ck = torch.load(out/'last.pt', weights_only=True)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, ck['model'][k]), k)

    def test_whole_epoch_budget_equals_epoch_mode(self):
        n = len(self.base_train())
        self.run_main(self.root/'epochs', *self.fixed(), '--epochs', '3')
        self.run_main(self.root/'updates', *self.fixed(), '--max-updates', str(3*n))
        a = torch.load(self.root/'epochs'/'last.pt', weights_only=True)
        b = torch.load(self.root/'updates'/'last.pt', weights_only=True)
        for k in a['model']:
            self.assertTrue(torch.equal(a['model'][k], b['model'][k]), k)
        self.assertEqual(b['epoch'], 3)
        # Legacy invocation keeps the legacy file set; the extended one adds exposure.json only.
        self.assertNotIn('exposure.json', {x.name for x in (self.root/'epochs').iterdir()})
        self.assertIn('exposure.json', {x.name for x in (self.root/'updates').iterdir()})

    def test_partial_final_epoch(self):
        train = self.base_train()
        budget = 2*len(train)+1
        out = self.root/'run'
        self.run_main(out, *self.fixed(), '--max-updates', str(budget))
        self.assert_same_model(self.manual(train, V1, budget), out)
        rows = (out/'history.csv').read_text().splitlines()
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[0].endswith('epoch_updates'))
        self.assertTrue(rows[-1].endswith(',1'))
        summary = json.loads((out/'training_summary.json').read_text())
        self.assertEqual((summary['optimizer_updates'], summary['complete_epochs'], summary['final_epoch_updates']),
                         (budget, 2, 1))
        exposure = json.loads((out/'exposure.json').read_text())
        self.assertEqual(sum(exposure['updates_per_path'].values()), budget)
        self.assertEqual(sorted(set(exposure['updates_per_path'].values())), [2, 3])

    def test_linear_path_is_used(self):
        train = self.base_train()
        out = self.root/'run'
        self.run_main(out, *self.fixed(), '--max-updates', str(len(train)+2), '--path-kind', 'linear')
        self.assert_same_model(self.manual(train, dict(V1, path_kind='linear'), len(train)+2), out)
        cfg = json.loads((out/'run_config.json').read_text())
        self.assertEqual(cfg['settings']['path_kind'], 'linear')
        self.assertEqual(cfg['provenance']['path_kind'], 'linear')

    def test_expanded_training_and_matched_initialisation(self):
        train = self.base_train()
        budget = len(train)+3
        self.run_main(self.root/'base', *self.fixed(), '--max-updates', str(budget), '--path-kind', 'linear',
                      '--noise-scale', '0')
        out = self.root/'expanded'
        self.run_main(out, *self.fixed(), '--max-updates', str(budget), '--path-kind', 'linear',
                      '--noise-scale', '0', *self.expansion())
        extra = [x for x in load_paths(self.extra) if x[0]['path_id'] in ('r1', 'r2')]
        self.assert_same_model(self.manual(train+extra, dict(V1, noise_scale=0., path_kind='linear'), budget), out)
        base = json.loads((self.root/'base'/'run_config.json').read_text())['provenance']
        prov = json.loads((out/'run_config.json').read_text())['provenance']
        self.assertEqual(prov['initial_parameters_sha256'], base['initial_parameters_sha256'])
        self.assertEqual((prov['base_train_paths'], prov['expansion_train_paths']), (len(train), 2))
        self.assertEqual(prov['expansion_membership_sha256'], self.digest(self.membership))
        split = json.loads((out/'split.json').read_text())
        self.assertEqual(split['train_expansion'], ['r1', 'r2'])
        self.assertFalse(set(split['train']) & set(split['outer_evaluation_not_used_in_training']))
        exposure = json.loads((out/'exposure.json').read_text())
        self.assertEqual(sum(exposure['updates_by_source'].values()), budget)
        self.assertNotIn('r3', exposure['updates_per_path'])

    def test_invalid_expansion_is_rejected(self):
        good = json.loads(json.dumps(self.spec))
        cases = [lambda s: s['provenance'].update(extra_paths_sha256='0'*64),           # other extra file
                 lambda s: s['provenance'].update(fold_manifest_sha256='0'*64),         # other fold manifest
                 lambda s: s.update(path_kind='archive'),                               # formulation mismatch
                 lambda s: s['folds']['fold_2']['excluded'].clear(),                    # r3 unaccounted
                 lambda s: s['folds']['fold_2']['excluded'][0].update(reason=''),       # no reason
                 lambda s: s['folds']['fold_2']['train'].append('r3'),                  # also excluded
                 lambda s: s['folds']['fold_2'].update(                                 # composition overlap
                     train=['r1', 'r2', 'r3'], excluded=[]),
                 lambda s: s['folds'].pop('fold_2'),
                 lambda s: s.update(schema='other')]
        for i, corrupt in enumerate(cases):
            self.spec = json.loads(json.dumps(good))
            corrupt(self.spec)
            self.write_membership()
            with self.assertRaises(SystemExit, msg=str(i)):
                self.run_main(self.root/f'bad{i}', *self.fixed(), '--max-updates', '5', '--path-kind', 'linear',
                              *self.expansion())

    def test_polar_id_overlap_and_id_collision_are_rejected(self):
        for rec in (extra_record('r4', 'Li1F1', [3, 9], .2, mpid='mp-p4'),   # polar ID of a fold_2 outer path
                    extra_record('p1', 'Li1F1', [3, 9], .2)):                # path ID collides with Smidt
            self.extra.write_text(json.dumps(dict(trajectories=[rec])))
            self.spec['provenance']['extra_paths_sha256'] = self.digest(self.extra)
            self.spec['folds']['fold_2'] = dict(train=[rec['path_id']], excluded=[])
            self.write_membership()
            with self.assertRaises(SystemExit, msg=rec['path_id']):
                self.run_main(self.root/('bad_'+rec['path_id']), *self.fixed(), '--max-updates', '5',
                              '--path-kind', 'linear', *self.expansion())

    def test_argument_rules(self):
        out = self.root/'run'
        for extra in (self.fixed()+['--max-updates', '5', '--epochs', '2'],
                      self.fixed()+['--max-updates', '0'],
                      ['--max-updates', '5'],                                         # not fixed-budget mode
                      self.fixed()+['--expansion-membership', str(self.membership)],  # paths missing
                      ['--fold-manifest', str(self.fx.folds), '--fold', 'fold_2', '--fold-model', 'C',
                       '--max-updates', '5', '--path-kind', 'linear', *self.expansion()]):
            with self.assertRaises(SystemExit):
                self.run_main(out, *extra)
        self.assertFalse(out.exists() and any(out.iterdir()))


if __name__ == '__main__':
    unittest.main()
