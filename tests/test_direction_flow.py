import unittest
import torch
from models.stage1.flow import PolarFlow, Trajectory, directional_loss, rollout, sample
from models.stage1.evaluate_flow import direction_metrics, scores


class DirectionFlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.z=torch.tensor([11,17])
        self.l=torch.eye(3)*4.
        self.f=torch.tensor([[0.,0.,0.],[.5,.5,.5]])
        self.end=self.f+torch.tensor([[.025,0.,0.],[-.025,0.,0.]])
        self.path=Trajectory(self.z,torch.stack([self.f,self.end]),torch.stack([self.l,self.l*1.01]),torch.tensor([0.,1.]))
        self.model=PolarFlow(hidden=8,layers=1,frequencies=2)

    def test_direction_loss(self):
        q=(self.end-self.f)@self.l
        self.assertAlmostEqual(float(directional_loss(q,q)),0.,places=6)
        self.assertAlmostEqual(float(directional_loss(-q,q)),2.,places=6)
        p=torch.zeros_like(q,requires_grad=True)
        loss=directional_loss(p,q)
        self.assertAlmostEqual(float(loss),1.,places=6)
        loss.backward()
        self.assertTrue(p.grad.isfinite().all())
        self.assertGreater(float(p.grad.norm()),0.)
        self.assertEqual(float(directional_loss(p,torch.zeros_like(q))),0.)

    def test_rollout_matches_sample_and_backpropagates(self):
        kwargs=dict(steps=3,cap_factor=5.)
        p=rollout(self.model,self.z,self.f,self.l,**kwargs,generator=torch.Generator().manual_seed(7))
        s=sample(self.model,self.z,self.f,self.l,**kwargs,generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(p['offset'],s['offset'])
        torch.testing.assert_close(p['strain'],s['strain'])
        self.assertTrue(p['offset'].requires_grad)
        self.assertFalse(s['offset'].requires_grad)
        loss,parts=self.model.loss(self.path,.3,reconstruction_weight=1.,endpoint_strain_weight=1.,direction_weight=.1,rollout_steps=3)
        self.assertIn('direction',parts)
        loss.backward()
        self.assertTrue(all(v.grad is not None and v.grad.isfinite().all() for v in self.model.parameters()))

    def test_diagnostics(self):
        q=self.end-self.f
        d=direction_metrics(q*.5,q,self.l,self.z)
        self.assertAlmostEqual(d['direction_cosine'],1.,places=6)
        self.assertAlmostEqual(d['magnitude_ratio'],.5,places=6)
        self.assertAlmostEqual(d['oracle_scale'],2.,places=6)
        self.assertAlmostEqual(d['oracle_scaled_rmsd_angstrom'],0.,places=6)
        self.assertEqual(d['positive_site_rate'],1.)
        d=direction_metrics(-q,q,self.l)
        self.assertAlmostEqual(d['direction_cosine'],-1.,places=6)
        self.assertEqual(d['oracle_scale'],0.)
        d=direction_metrics(torch.zeros_like(q),q,self.l)
        self.assertIsNone(d['direction_cosine'])
        self.assertEqual(d['positive_site_rate'],0.)
        row=dict(identity_rmsd_angstrom=.1,rmsd_angstrom=None,nonpolar_geometry_valid=False)
        self.assertEqual(scores([row])['direction_cosine_n_candidates'],0)

    def test_zero_weights_preserve_baseline(self):
        a,parts=self.model.loss(self.path,.4,generator=torch.Generator().manual_seed(9))
        b,more=self.model.loss(self.path,.4,generator=torch.Generator().manual_seed(9),reconstruction_weight=0.,direction_weight=0.)
        torch.testing.assert_close(a,b)
        self.assertEqual(set(parts),set(more))
