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
from models.stage1.grouped_folds import BOUNDS, fold_cohort, in_bounds
from models.stage1.train_flow import load_paths, train_epoch
from models.stage1.flow import PolarFlow

# Endpoint dmax (Å) of a single moving Na atom in a 4 Å cubic NaCl-like cell.
DMAX = {'p1': .05, 'p2': .1, 'p3': .2, 'p4': .3, 'p5': .45, 'p6': .08,
        'p7': .15, 'p8': .35, 'p9': .02, 'h1': .12}
FOLD = {'p1': 'fold_1', 'p2': 'fold_1', 'p3': 'fold_1', 'p4': 'fold_2', 'p5': 'fold_2',
        'p6': 'fold_2', 'p7': 'fold_3', 'p8': 'fold_3', 'p9': 'fold_3'}


def record(pid, d):
    f0 = [[0., 0., 0.], [.5, .5, .5]]
    # Centered motion: Na +d/2, Cl -d/2 along x -> per-atom |u| = d/2; use d to get dmax = d.
    s = d/4.
    f1 = [[s, 0., 0.], [.5-s, .5, .5]]
    lat = [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]]
    return dict(path_id=pid, mpid='mp-'+pid, formula='Na1Cl1' if pid != 'h1' else 'K1Br1',
                frame_ids=[pid+'-0', pid+'-1'], times=[0., 1.], z=[11, 17],
                frac=[f0, f1], lattice=[lat, lat])


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.paths = self.root/'paths.json'
        self.paths.write_text(json.dumps(dict(trajectories=[record(p, d) for p, d in DMAX.items()])))
        sha = hashlib.sha256(self.paths.read_bytes()).hexdigest()
        folds = {}
        for f in ('fold_1', 'fold_2', 'fold_3'):
            rest = [p for p in FOLD if FOLD[p] != f]
            folds[f] = dict(outer_evaluation=sorted(p for p in FOLD if FOLD[p] == f),
                            cohorts={m: dict(min_dmax_angstrom=lo, max_dmax_exclusive_angstrom=hi,
                                             train=sorted(p for p in rest if in_bounds(DMAX[p], lo, hi)))
                                     for m, (lo, hi) in BOUNDS.items()})
        self.manifest = dict(provenance=dict(paths_sha256=sha), historical_test=['h1'], folds=folds)
        self.folds = self.root/'folds.json'
        self.write()

    def write(self):
        self.folds.write_text(json.dumps(self.manifest))


class GroupedFoldTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.fx = Fixture(self.tmp.name)
        self.rows = load_paths(self.fx.paths)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fixture_dmax(self):
        from data_pipeline.distortion_database import metrics
        for r, _ in self.rows:
            self.assertAlmostEqual(metrics(r)['endpoint_dmax'], DMAX[r['path_id']], places=12)

    def test_bounds_lower_inclusive_upper_exclusive(self):
        self.assertTrue(in_bounds(.1, *BOUNDS['B']))
        self.assertFalse(in_bounds(.1, *BOUNDS['A']))
        self.assertTrue(in_bounds(.3, *BOUNDS['C']))
        self.assertFalse(in_bounds(.3, *BOUNDS['B']))
        self.assertTrue(all(in_bounds(x, *BOUNDS['D']) for x in (0., .1, .3, 5.)))

    def test_cohorts_exclude_outer_and_historical_test(self):
        for f in ('fold_1', 'fold_2', 'fold_3'):
            union = []
            for m in 'ABC':
                train, outer = fold_cohort(self.fx.folds, f, m, self.rows, self.fx.paths)
                ids = {r['path_id'] for r, _ in train}
                outer_ids = {r['path_id'] for r, _ in outer}
                self.assertFalse(ids & outer_ids)
                self.assertNotIn('h1', ids | outer_ids)
                union += ids
            d, _ = fold_cohort(self.fx.folds, f, 'D', self.rows, self.fx.paths)
            self.assertEqual(sorted(union), sorted(r['path_id'] for r, _ in d))
            self.assertEqual(len(union), len(set(union)))
        b, _ = fold_cohort(self.fx.folds, 'fold_3', 'B', self.rows, self.fx.paths)
        self.assertEqual([r['path_id'] for r, _ in b], ['p2', 'p3'])  # 0.1 inclusive

    def test_invalid_membership_is_rejected(self):
        good = json.loads(json.dumps(self.fx.manifest))

        def cohort(m, manifest):
            return manifest['folds']['fold_1']['cohorts'][m]
        cases = [('A', lambda x: cohort('A', x)['train'].append('p7')),            # medium path in A
                 ('B', lambda x: cohort('B', x)['train'].append('p3')),            # outer path in training
                 ('B', lambda x: cohort('B', x)['train'].append('h1')),            # historical test
                 ('C', lambda x: cohort('C', x)['train'].remove('p8')),            # incomplete cohort
                 ('B', lambda x: cohort('B', x).update(min_dmax_angstrom=None)),   # bound mismatch
                 ('B', lambda x: x['provenance'].update(paths_sha256='0'*64))]     # other trajectory file
        for model, corrupt in cases:
            self.fx.manifest = json.loads(json.dumps(good))
            corrupt(self.fx.manifest)
            self.fx.write()
            with self.assertRaises(ValueError):
                fold_cohort(self.fx.folds, 'fold_1', model, self.rows, self.fx.paths)

    def run_main(self, out, *extra):
        argv = ['train_flow', '--paths', str(self.fx.paths), '--out', str(out), '--epochs', '3',
                '--threads', '1', '--hidden', '8', '--layers', '1', '--frequencies', '2', *extra]
        with mock.patch.object(sys, 'argv', argv):
            train_flow.main()

    def test_fixed_budget_never_touches_outer_or_test(self):
        out = Path(self.tmp.name)/'run'
        seen = []
        real = train_flow.train_epoch

        def spy(model, paths, *args, **kwargs):
            seen.append(([r['path_id'] for r, _ in paths], kwargs.get('optimizer', args[3] if len(args) > 3 else None)))
            return real(model, paths, *args, **kwargs)
        with mock.patch.object(train_flow, 'train_epoch', spy):
            self.run_main(out, '--fold-manifest', str(self.fx.folds), '--fold', 'fold_1', '--fold-model', 'D')
        train_ids = self.fx.manifest['folds']['fold_1']['cohorts']['D']['train']
        self.assertEqual(len(seen), 3)
        for ids, optimizer in seen:
            self.assertEqual(sorted(ids), train_ids)          # only training paths, every call trains
            self.assertIsNotNone(optimizer)
        self.assertEqual(sorted(x.name for x in out.iterdir()),
                         ['history.csv', 'last.pt', 'run_config.json', 'split.json', 'training_summary.json'])
        ck = torch.load(out/'last.pt', weights_only=True)
        self.assertEqual(ck['epoch'], 3)
        self.assertEqual(ck['provenance']['fold'], 'fold_1')
        self.assertEqual(ck['provenance']['fold_model'], 'D')
        self.assertEqual(ck['provenance']['fold_manifest_sha256'], hashlib.sha256(self.fx.folds.read_bytes()).hexdigest())
        summary = json.loads((out/'training_summary.json').read_text())
        self.assertEqual(summary['optimizer_updates'], 3*len(train_ids))
        self.assertFalse(any(summary['evaluated'].values()))
        header = (out/'history.csv').read_text().splitlines()[0]
        self.assertNotIn('val_', header)

    def test_fixed_budget_equals_plain_training_loop(self):
        out = Path(self.tmp.name)/'run'
        self.run_main(out, '--fold-manifest', str(self.fx.folds), '--fold', 'fold_2', '--fold-model', 'D', '--seed', '7')
        ck = torch.load(out/'last.pt', weights_only=True)
        torch.manual_seed(7)
        train, _ = fold_cohort(self.fx.folds, 'fold_2', 'D', load_paths(self.fx.paths), self.fx.paths)
        model = PolarFlow(hidden=8, layers=1, frequencies=2)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        rng, gen = random.Random(7), torch.Generator().manual_seed(7)
        settings = dict(noise_scale=.25, floor=.01, lattice_weight=1., magnitude_weight=1.)
        for _ in range(3):
            train_epoch(model, train, settings, rng, gen, opt)
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, ck['model'][k]), k)

    def test_argument_exclusivity(self):
        out = Path(self.tmp.name)/'run'
        for extra in (['--fold-manifest', str(self.fx.folds)],
                      ['--fold-manifest', str(self.fx.folds), '--fold', 'fold_1', '--fold-model', 'A',
                       '--split', 'x.json', '--cohort', 'dmax_030'],
                      ['--fold-manifest', str(self.fx.folds), '--fold', 'fold_1', '--fold-model', 'A',
                       '--time-samples', '9']):
            with self.assertRaises(SystemExit):
                self.run_main(out, *extra)


if __name__ == '__main__':
    unittest.main()
