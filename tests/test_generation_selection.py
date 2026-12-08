import unittest
import torch
from models.stage1.flow import PolarFlow, Trajectory
from models.stage1.generation_selection import evaluate_generation, draw_seed, feasible, guardrails, selection_key


class GenerationSelectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(1)
        z=torch.tensor([11,17])
        f=torch.tensor([[0.,0.,0.],[.5,.5,.5]])
        l=torch.eye(3)*4
        end=f+torch.tensor([[.025,0.,0.],[-.025,0.,0.]])
        self.path=Trajectory(z,torch.stack([f,end]),torch.stack([l,l]),torch.tensor([0.,1.]))
        self.rows=[(dict(path_id='p1',mpid='mp-1',formula='NaCl'),self.path)]
        self.model=PolarFlow(hidden=8,layers=1,frequencies=2)
        self.settings=dict(noise_scale=.25,floor=.01)

    def test_fixed_seeds_and_no_parameter_update(self):
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        state=torch.random.get_rng_state().clone()
        a=evaluate_generation(self.model,self.rows,self.settings,candidates=2,steps=3)
        b=evaluate_generation(self.model,self.rows,self.settings,candidates=2,steps=3)
        self.assertEqual(a,b)
        self.assertEqual(a['summary']['finite'],2)
        self.assertEqual(a['summary']['direction_attempts'],2)
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        for k,v in self.model.state_dict().items():
            torch.testing.assert_close(v,before[k])
        self.assertNotEqual(draw_seed(42,'p1',0),draw_seed(42,'p1',1))

    def test_guardrails_and_ties(self):
        s=dict(finite=10,attempts=10,mean_rmsd=.2,mean_strain_error=.1,direction_score=.4)
        limits=guardrails(s)
        self.assertTrue(feasible(s,limits))
        self.assertFalse(feasible(dict(s,finite=9),limits))
        self.assertFalse(feasible(dict(s,mean_rmsd=.3),limits))
        self.assertGreater(selection_key(s,5),selection_key(s,10))
        self.assertGreater(selection_key(dict(s,mean_rmsd=.19),10),selection_key(s,5))
        self.assertGreater(selection_key(dict(s,direction_score=.5),10),selection_key(s,5))

    def test_stationary_and_negligible_reference(self):
        for p in self.model.parameters():
            p.data.zero_()
        stationary=evaluate_generation(self.model,self.rows,dict(noise_scale=0.,floor=.01),candidates=2,steps=2)
        self.assertEqual(stationary['summary']['direction_score'],-1.)
        self.assertEqual(stationary['summary']['direction_defined'],0)
        p=self.path
        zero=Trajectory(p.z,torch.stack([p.polar,p.polar]),torch.stack([p.lattice,p.lattice]),torch.tensor([0.,1.]))
        both=self.rows+[(dict(path_id='p2',mpid='mp-2',formula='NaCl'),zero)]
        result=evaluate_generation(self.model,both,self.settings,candidates=2,steps=2)
        self.assertEqual(result['summary']['excluded_direction_paths'],1)
        self.assertEqual(result['summary']['attempts'],4)
        self.assertEqual(result['summary']['direction_attempts'],2)

    def test_diagnostics_do_not_change_baseline_loss(self):
        a,_=self.model.loss(self.path,.3,generator=torch.Generator().manual_seed(1))
        b,parts=self.model.loss(self.path,.3,generator=torch.Generator().manual_seed(1),
                                endpoint_diagnostics=True,rollout_steps=2)
        torch.testing.assert_close(a,b)
        self.assertIn('direction',parts)
