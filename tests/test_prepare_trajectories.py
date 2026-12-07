import unittest

from data_pipeline.prepare_trajectories import LABELS, prepare, parse_workflow


class PrepareTrajectoriesTests(unittest.TestCase):
    def test_original_order_and_dedup(self):
        try:
            from pymatgen.core import Structure, Lattice
        except ImportError:
            self.skipTest('pymatgen required')
        lattice=Lattice.tetragonal(4,4.2)
        z=[56,22,8,8,8]
        frames=[]
        for i in range(10):
            f=[[0,0,0],[.5,.5,.56-.06*i/9],[.5,.5,0],[.5,0,.5],[0,.5,.5]]
            frames.append(Structure(lattice,z,f).as_dict())
        w=dict(wfid='wfid_test',polar_id='mp-1',nonpolar_id='mp-2',
               workflow_status='COMPLETED',structures=frames[::-1],
               static_task_labels=LABELS[::-1],polar_spacegroup=99,nonpolar_spacegroup=123)
        seed=dict(seed_id='s1',polar_mpid='mp-100',parent_id='mp-200',
                  historical_polar_ids=['mp-1'],historical_parent_ids=['mp-2'],
                  formula='BaTiO3',contributions=[dict(identifier='wfid_test')])
        records,audit=prepare([seed,dict(seed,seed_id='s2')],[w])
        self.assertEqual(len(records),1)
        self.assertEqual(len(records[0]['frac']),10)
        self.assertEqual(audit['summary']['n_ready_seed_rows'],2)
        self.assertAlmostEqual(records[0]['frac'][0][1][2],.56)
        self.assertAlmostEqual(records[0]['frac'][-1][1][2],.5)
        with self.assertRaisesRegex(ValueError,'incomplete'):
            parse_workflow(dict(w,structures=frames[:-1]),seed)
        with self.assertRaisesRegex(ValueError,'historical'):
            parse_workflow(dict(w,polar_id='mp-3'),seed)


if __name__=='__main__':
    unittest.main()
