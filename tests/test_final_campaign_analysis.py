"""Synthetic postprocessing tests; no model fitting or real campaign needed."""
import unittest
import numpy as np
from models.stage1.final_campaign_analysis import endpoint, ros, paired, flag, rms


class FinalCampaignAnalysis(unittest.TestCase):
    def test_endpoint_identity(self):
        q=np.array([[.1,0,0],[-.1,0,0]])
        e=np.zeros((3,3))
        for factor,skill in ((0,0),(.5,.75),(1,1),(2,0),(-1,-3)):
            m,_=endpoint(factor*q,e,q,e,np.eye(3))
            self.assertAlmostEqual(m['draw_skill_positive'],skill)
            self.assertAlmostEqual(m['relative_rmsd']**2,m['longitudinal2']+m['transverse2'])
        m,_=endpoint(q+np.array([1.,2.,3.]),e,q,e,np.eye(3))
        self.assertAlmostEqual(m['rmsd'],0)

    def test_ros_distinct_support(self):
        rows=[dict(reference_rms=.1,mean_e2=.0025),dict(reference_rms=.001,mean_e2=.0001),
              dict(reference_rms=0.,mean_e2=.0001),dict(reference_rms=.2,mean_e2=None)]
        self.assertAlmostEqual(ros(rows)[0],1-.0027/.010001)
        self.assertEqual(ros(rows)[1],3)
        self.assertAlmostEqual(ros(rows,0.)[0],1-.0026/.010001)
        self.assertAlmostEqual(ros(rows,.01)[0],.75)
        self.assertIsNone(ros([dict(reference_rms=0.,mean_e2=0.)])[0])

    def test_paired_clusters(self):
        keys=('mean_rmsd','best_rmsd','mean_strain_error','mean_projection',
              'mean_longitudinal2','mean_transverse2','diversity','valid_nonpolar_0p01_rate',
              'any_valid_0p01','unique_valid_nonpolar_scaled')
        l=[]; r=[]
        for i,g in enumerate(('a','a','b')):
            x=dict(path_id=str(i),group=g,reference_rms=1.,mean_e2=.25,**dict.fromkeys(keys,.5))
            y=dict(x,mean_e2=1.,**dict.fromkeys(keys,1.))
            l.append(x);r.append(y)
        result=paired(l,r,draws=100)
        self.assertEqual(result[0]['groups'],2)
        self.assertAlmostEqual(result[0]['delta_left_minus_right'],-.5)
        self.assertAlmostEqual(result[-1]['delta_left_minus_right'],.75)
        with self.assertRaises(ValueError):
            paired(l,r[:-1])

    def test_flags(self):
        self.assertIsNone(flag(''))
        self.assertFalse(flag('False'))
        self.assertTrue(flag('True'))
        with self.assertRaises(ValueError):
            flag('unknown')


if __name__=='__main__':
    unittest.main()
