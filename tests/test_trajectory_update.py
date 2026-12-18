import random
import unittest

import torch

from data_pipeline.trajectory_audit import target_consistency, distortion_band, split_membership
from models.stage1.flow import Trajectory, center
from models.stage1.train_flow import sample_times, train_epoch


class TrajectoryUpdateTests(unittest.TestCase):
    def test_target_consistency_at_all_knots(self):
        l = torch.eye(3,dtype=torch.float64)*4
        f = l.new_tensor([[0.,0.,0.],[.5,.5,.5]])
        d = center(l.new_tensor([[.04,.01,0.],[-.01,0.,.03]]))
        path = Trajectory(torch.tensor([11,17]),torch.stack([f,f+.2*d,f+d]),
                          torch.stack([l,l*1.03,l*1.01]),l.new_tensor([0.,.4,1.]))
        xi = center(l.new_tensor([[.01,-.02,0.],[.03,.01,.02]]))
        for kind in ('archive','linear'):
            errors = target_consistency(path,xi,kind)
            self.assertLess(max(v for check in errors.values() for v in check.values()),1e-10)

    def test_sampling_and_legacy_rng(self):
        a,b = random.Random(42),random.Random(42)
        self.assertEqual(sample_times(a),[b.random()])
        self.assertEqual(a.getstate(),b.getstate())
        a,b = random.Random(42),random.Random(42)
        self.assertEqual(sample_times(a,9,'stratified'),sample_times(b,9,'stratified'))
        for j,t in enumerate(sample_times(a,9,'stratified')):
            self.assertGreaterEqual(t,j/9)
            self.assertLess(t,(j+1)/9)
        for n,mode in ((0,'uniform'),(1,'bad')):
            with self.assertRaises(ValueError):
                sample_times(a,n,mode)

    def test_average_gradient_one_update(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.tensor(.1,dtype=torch.float64))
            def loss(self,path,t,generator=None):
                loss = (self.w-.2*t).square()
                return loss,dict(coordinate=loss)
        model=Toy()
        opt=torch.optim.SGD(model.parameters(),lr=.5)
        times=sample_times(random.Random(42),9,'stratified')
        expected_loss=sum((.1-.2*t)**2 for t in times)/9
        expected_grad=sum(2*(.1-.2*t) for t in times)/9
        result=train_epoch(model,[({'path_id':'p'},None)],{},random.Random(42),None,opt,
                           time_samples=9,time_sampling='stratified')
        self.assertAlmostEqual(result['loss'],expected_loss,places=12)
        self.assertAlmostEqual(model.w.item(),.1-.5*expected_grad,places=12)

    def test_split_and_distortion_boundaries(self):
        self.assertEqual([distortion_band(x) for x in (.09,.1,.299,.3)],
                         ['low','medium','medium','high'])
        s=dict(provenance=dict(paths_sha256='hash'),train=['a'],validation=['b'],test=['c'])
        self.assertEqual(split_membership(s,'hash',['a','b','c']),
                         dict(a='train',b='validation',c='test'))
        with self.assertRaises(ValueError):
            split_membership(s,'wrong',['a','b','c'])
        with self.assertRaises(ValueError):
            split_membership(s,'hash',['a','b'])


if __name__ == '__main__':
    unittest.main()
