import unittest
import numpy as np
import torch

from data_pipeline.distortion_database import metrics, fixed_split
from data_pipeline.prepare_ricci_benchmark import band
from data_pipeline.prepare_trajectories import full_seeds
from models.stage1.evaluate_flow import internal_error, scores, aggregate
from models.stage1.lattice import target_strain


class PilotTests(unittest.TestCase):
    def test_distortion_matches_model_metric(self):
        l=np.diag([4.,5.,6.])
        frac=np.array([[[0.,0,0],[.5,.5,.5]],[[.1,.1,0],[.5,.6,.5]]])
        r=dict(path_id='p',mpid='mp-1',formula='BaO',z=[56,8],
               frac=frac.tolist(),lattice=[l.tolist(),(1.05*l).tolist()])
        m=metrics(r)
        self.assertAlmostEqual(m['endpoint_dmax'],.2)
        self.assertAlmostEqual(m['endpoint_rms'],.2)
        e=target_strain(torch.tensor(l),torch.tensor(1.05*l))
        self.assertAlmostEqual(m['endpoint_strain_norm'],float(e.norm()))
        self.assertAlmostEqual(m['species']['56']['endpoint_rms'],.2)

    def test_source_join(self):
        w=dict(wfid='wfid_1',cid='cid_a',polar_id='mp-1',nonpolar_id='mp-2',
               workflow_status='COMPLETED')
        d=dict(_id={'$oid':'a'},polar_id='mp-1',nonpolar_id='mp-2')
        m=dict(id='a',identifier='wfid_1',project='ferroelectrics',formula='BaO',
               data=dict(polar={'mpid':'mp-1'},nonpolar={'mpid':'mp-2'},
                         workflow=dict(category='smooth',status='COMPLETED')))
        seeds,ledger=full_seeds([m],[w],[d])
        self.assertEqual(len(seeds),1)
        self.assertEqual(ledger[0]['status'],'eligible')
        seeds,ledger=full_seeds([m],[w],[dict(d,polar_id='mp-3')])
        self.assertEqual(seeds,[])
        self.assertIn('original_distortion_link_mismatch',ledger[0]['reasons'])

    def test_split_no_formula_or_alias_leakage(self):
        rows=[dict(path_id=str(i),mpid='mp-'+str(i+1),formula=f,endpoint_dmax=.05)
              for i,f in enumerate(['BaO','O2Ba2','MgO','CaO','LiF','NaCl','KBr','CsI','ZnS'])]
        manifest=[dict(source='smidt',polar_mpid='mp-3',historical_polar_ids=['mp-4'])]
        s=fixed_split(rows,manifest)
        role={i:k for k,ids in s.items() for i in ids}
        self.assertEqual(role['0'],role['1'])
        self.assertEqual(role['2'],role['3'])
        self.assertEqual(len(role),len(rows))
        self.assertEqual(s,fixed_split(rows,manifest))

    def test_eval_metrics_keep_failed_denominator(self):
        l=torch.eye(3)*4
        ref=torch.tensor([[.05,0,0],[-.05,0,0]])
        self.assertAlmostEqual(internal_error(torch.zeros_like(ref),ref,l),.2,places=6)
        base=dict(pair_id='p',identity_rmsd_angstrom=.2,nonpolar_geometry_valid=False)
        rows=[dict(base,rmsd_angstrom=.1,strain_error=.01,nonpolar_geometry_valid=True,unique_valid=True),
              dict(base,rmsd_angstrom=None)]
        m=scores(rows)
        self.assertEqual(m['nonpolar_success_rate'],.5)
        self.assertEqual(m['relative_best_rmsd'],.5)
        self.assertEqual(m['failed_candidates'],1)
        self.assertEqual(aggregate(rows)['input_success_rate'],1.)
        self.assertEqual([band(p) for p in (9.9,10,49.9,50)],['low','medium','medium','high'])


if __name__=='__main__':
    unittest.main()
