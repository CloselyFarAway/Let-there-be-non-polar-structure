import unittest

import torch

from models.stage1.flow import PolarFlow, Trajectory, bound_offset, noise_draw, sample


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.z=torch.tensor([56,22,8,8,8])
        self.f=torch.tensor([[0.,0.,0.],[.5,.5,.56],[.5,.5,0.],[.5,0.,.5],[0.,.5,.5]])
        self.l=torch.diag(torch.tensor([4.,4.,4.2]))
        end=self.f.clone()
        end[1,2]=.5
        mid=(self.f+end)/2
        mid[2,0]+=.03  # nonlinear archived-frame example, not endpoint interpolation
        self.path=Trajectory(self.z,torch.stack([self.f,mid,end]),
                             torch.stack([self.l,self.l*.995,self.l*.99]),
                             torch.tensor([0.,.4,1.]))
        self.model=PolarFlow(hidden=16,layers=1,frequencies=3)

    def test_frame_and_derivative(self):
        x,e,v,w=self.path.at(.4)
        torch.testing.assert_close(x,self.path.offsets[1])
        torch.testing.assert_close(e,self.path.strains[1])
        torch.testing.assert_close(v,(self.path.offsets[2]-x)/.6)
        torch.testing.assert_close(self.path.at(1.)[0],self.path.offsets[-1])

    def test_noise_target_and_loss(self):
        h=self.model.polar_context(self.z,self.f,self.l)
        rms,maximum=self.model.scales(h,self.z)
        self.assertTrue((maximum>=rms).all())
        torch.testing.assert_close(rms[2],rms[3])
        self.assertGreater(self.path.rms_target[1],self.path.rms_target[2])
        xi=noise_draw(self.z,self.l,rms,generator=torch.Generator().manual_seed(4))
        torch.testing.assert_close(xi.mean(0),torch.zeros(3),atol=1e-7,rtol=0)
        t=.2
        dt=.0001
        x,e,dx,de=self.path.at(t)
        x2=self.path.at(t+dt)[0]
        numerical=((x2+(1-t-dt)*xi)-(x+(1-t)*xi))/dt
        torch.testing.assert_close(numerical,dx-xi,atol=1e-4,rtol=1e-3)
        loss,parts=self.model.loss(self.path,.2)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in self.model.parameters()))

    def test_sample_constraints(self):
        self.model.eval()
        result=sample(self.model,self.z,self.f,self.l,steps=4,
                      generator=torch.Generator().manual_seed(2),save_path=True)
        self.assertEqual(len(result['frames']),5)
        self.assertTrue(((result['offset']@self.l).norm(dim=-1)<=result['caps']+1e-6).all())
        self.assertTrue(torch.isfinite(result['lattice']).all())
        other=sample(self.model,self.z,self.f,self.l,steps=4,
                     generator=torch.Generator().manual_seed(3))
        self.assertFalse(torch.allclose(result['offset'],other['offset']))
        capped,hit=bound_offset(torch.ones_like(self.f)*0.1+self.f,self.l,torch.full((5,),.01))
        self.assertTrue(hit)
        torch.testing.assert_close(capped.mean(0),torch.zeros(3),atol=1e-7,rtol=0)
        self.assertTrue(((capped@self.l).norm(dim=-1)<=.010001).all())


if __name__=='__main__':
    unittest.main()
