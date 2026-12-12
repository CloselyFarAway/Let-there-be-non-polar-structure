import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from data_pipeline.audit_ricci_membership import audit
from models.stage1.train_flow import load_paths
from models.stage1.training_expansion import expansion_cohort

CUBE = [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]]


def cscl(pid, mpid, formula, z, d=.2, a=4.):
    s = d/4.
    lat = [[a, 0., 0.], [0., a, 0.], [0., 0., a]]
    return dict(path_id=pid, mpid=mpid, formula=formula, frame_ids=[pid+'-0', pid+'-1'], times=[0., 1.], z=z,
                frac=[[[0., 0., 0.], [.5, .5, .5]], [[s, 0., 0.], [.5-s, .5, .5]]], lattice=[lat, lat])


def rocksalt(pid, mpid):
    lat = [[5.6, 0., 0.], [0., 5.6, 0.], [0., 0., 5.6]]
    na = [[0., 0., 0.], [0., .5, .5], [.5, 0., .5], [.5, .5, 0.]]
    cl = [[.5, 0., 0.], [.5, .5, .5], [0., 0., .5], [0., .5, 0.]]
    moved = [[x+.01, y, z] for x, y, z in na]
    return dict(path_id=pid, mpid=mpid, formula='NaCl', frame_ids=[pid+'-0', pid+'-1'], times=[0., 1.],
                z=[11]*4+[17]*4, frac=[na+cl, moved+cl], lattice=[lat, lat])


class RicciMembershipAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        smidt = [cscl('p1', 'mp-101', 'LiF', [3, 9]), cscl('p2', 'mp-102', 'NaCl', [11, 17]),
                 cscl('p3', 'mp-103', 'KBr', [19, 35]), cscl('h1', 'mp-109', 'CsI', [55, 53])]
        same = dict(cscl('ricci_same', 'mp-204', 'NaCl', [11, 17]))       # identical structure to p2
        ricci = [cscl('ricci_a_new', 'mp-201', 'RbI', [37, 53]), cscl('ricci_b_dup', 'mp-202', 'RbI', [37, 53]),
                 rocksalt('ricci_poly', 'mp-203'), same,
                 cscl('ricci_alias', 'mp-903', 'MgO', [12, 8]), cscl('ricci_hist', 'mp-205', 'CsI', [55, 53], a=4.3)]
        self.smidt, self.ricci = root/'smidt.json', root/'ricci.json'
        self.smidt.write_text(json.dumps(dict(trajectories=smidt)))
        self.ricci.write_text(json.dumps(dict(trajectories=ricci)))
        outer = dict(fold_1=['p1'], fold_2=['p2'], fold_3=['p3'])
        dev = {'p1', 'p2', 'p3'}
        self.folds = root/'folds.json'
        self.folds.write_text(json.dumps(dict(historical_test=['h1'], folds={
            f: dict(outer_evaluation=o, cohorts=dict(D=dict(train=sorted(dev-set(o))))) for f, o in outer.items()})))
        self.manifest = root/'manifest.json'
        self.manifest.write_text(json.dumps([dict(source='smidt', polar_mpid='mp-103', historical_polar_ids=['mp-903'],
                                                  parent_id=None, historical_parent_ids=[])]))
        self.membership, self.summary = audit(self.smidt, self.folds, self.manifest, self.ricci)

    def tearDown(self):
        self.tmp.cleanup()

    def reason(self, fold, pid):
        return {e['path_id']: e['reason'] for e in self.membership['folds'][fold]['excluded']}.get(pid, '')

    def test_per_fold_membership(self):
        train = {f: v['train'] for f, v in self.membership['folds'].items()}
        self.assertEqual(train, dict(fold_1=['ricci_a_new', 'ricci_poly'], fold_2=['ricci_a_new'],
                                     fold_3=['ricci_a_new', 'ricci_poly']))
        self.assertFalse(self.summary['identical_membership_all_folds'])
        self.assertEqual(self.summary['fold_differences_vs_fold_1']['fold_2']['missing_here'], ['ricci_poly'])

    def test_reasons(self):
        self.assertIn('held_out_composition:p2', self.reason('fold_2', 'ricci_poly'))
        self.assertNotIn('structure', self.reason('fold_2', 'ricci_poly'))        # polymorph, not the same structure
        self.assertIn('held_out_structure_polar_endpoint:p2', self.reason('fold_2', 'ricci_same'))
        self.assertIn('smidt_training_structure_polar_endpoint:p2', self.reason('fold_1', 'ricci_same'))
        self.assertIn('held_out_alias:p3', self.reason('fold_3', 'ricci_alias'))
        self.assertIn('smidt_training_same_material:p3', self.reason('fold_1', 'ricci_alias'))
        for f in ('fold_1', 'fold_2', 'fold_3'):
            self.assertIn('held_out_composition:h1', self.reason(f, 'ricci_hist'))
            self.assertIn('ricci_structure_duplicate_of:ricci_a_new', self.reason(f, 'ricci_b_dup'))

    def test_every_record_accounted_and_loader_accepts(self):
        ids = {r['path_id'] for r, _ in load_paths(self.ricci)}
        path = Path(self.tmp.name)/'membership.json'
        path.write_text(json.dumps(self.membership))
        base, extra = load_paths(self.smidt), load_paths(self.ricci)
        for f, v in self.membership['folds'].items():
            self.assertEqual(set(v['train']) | {e['path_id'] for e in v['excluded']}, ids)
            got = expansion_cohort(path, f, 'linear', self.folds, self.smidt, base, self.ricci, extra)
            self.assertEqual([r['path_id'] for r, _ in got], v['train'])
            self.assertEqual(self.summary['folds'][f]['membership_sha256'],
                             hashlib.sha256('\n'.join(v['train']).encode()).hexdigest())


if __name__ == '__main__':
    unittest.main()
