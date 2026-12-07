import unittest
import numpy as np
from data_pipeline.prepare_ricci_benchmark import orient_metric, source_named_review


class RicciRoleTests(unittest.TestCase):
    def test_metric_orientation(self):
        p=np.array([[4.,.1,0],[0,5.,.2],[.3,0,6.]])
        l=np.array([[-4.1,0,0],[0,5.,.3],[0,0,6.1]])
        out=orient_metric(l,p)
        self.assertGreater(np.linalg.det(out),0)
        np.testing.assert_allclose(out@out.T,l@l.T,atol=1e-10)
        f=np.array([.2,.3,.4])
        self.assertAlmostEqual(np.linalg.norm(f@out),np.linalg.norm(f@l))
        with self.assertRaises(ValueError):
            orient_metric(np.zeros((3,3)),p)

    def test_exact_name_mapping_no_order_assumption(self):
        raw=dict(id='c',structures=[dict(id='a'),dict(id='b'),dict(id='c')])
        names={'a':'parent_dft','b':'parent_initial','c':'input'}
        mapping={'parent_dft':'relaxed','parent_initial':'pseudo','input':'polar'}
        r=source_named_review(raw,names,mapping)
        self.assertEqual(r['polar_structure_id'],'c')
        self.assertEqual(r['relaxed_nonpolar_structure_id'],'a')
        self.assertEqual(r['pseudo_structure_id'],'b')
        self.assertIsNone(source_named_review(raw,names,{}))
        self.assertIsNone(source_named_review(raw,dict(names,c='parent_dft'),mapping))
