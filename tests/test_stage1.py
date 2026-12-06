import unittest
import torch
from models.stage1.model import Stage1, endpoint_loss, matched_loss
from models.stage1.augmentation import augment
from models.stage1.lattice import target_strain


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.z = torch.tensor([56, 22, 8, 8, 8])
        self.f = torch.tensor([[0.,0.,0.],[.5,.5,.56],[.5,.5,0.],[.5,0.,.5],[0.,.5,.5]])
        self.l = torch.tensor([[4.,0.,0.],[.2,4.,0.],[0.,.1,4.2]])
        self.parent = self.f.clone()
        self.parent[1, 2] = .5
        self.model = Stage1(hidden=24, layers=2, frequencies=4)

    def test_forward_backward(self):
        p = self.model(self.z, self.f, self.l)
        loss, _ = endpoint_loss(p, self.parent-self.f, self.l, self.l * .99)
        loss.backward()
        self.assertEqual(p['frac'].shape, (5,3))
        self.assertTrue(all(x.grad is not None and x.grad.isfinite().all() for x in self.model.parameters()))

    def test_invariances(self):
        p = self.model(self.z, self.f, self.l)
        order = torch.tensor([3,0,4,1,2])
        shift = torch.tensor([[1.,0.,-1.],[0.,2.,0.],[0.,0.,1.],[0.,0.,0.],[-1.,0.,0.]])
        q = self.model(self.z[order], (self.f+shift+.37)[order], self.l)
        torch.testing.assert_close(q['delta'], p['delta'][order], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(q['lattice'], p['lattice'], atol=2e-5, rtol=2e-5)
        rot = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        r = self.model(self.z, self.f, self.l @ rot)
        torch.testing.assert_close(r['delta'], p['delta'], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(r['lattice'], p['lattice'] @ rot, atol=2e-5, rtol=2e-5)

    def test_strain_cap(self):
        with torch.no_grad():
            self.model.lattice_head.weight.normal_(0, 100)
        p = self.model(self.z, self.f, self.l)
        stretches = torch.linalg.svdvals(torch.linalg.solve(self.l, p['lattice']))
        # Correct physical deformation: lattice_new = lattice_old @ F.
        self.assertTrue((stretches <= 1.10001).all() and (stretches >= 1/1.1-1e-5).all())
        torch.testing.assert_close(target_strain(self.l, p['lattice']), p['strain'], atol=2e-6, rtol=2e-5)

    def test_multihead_assignment(self):
        try:
            import scipy
        except ImportError:
            self.skipTest('scipy is installed with requirements-data')
        model = Stage1(hidden=24,layers=2,frequencies=4,num_candidates=3)
        predictions=model.candidates(self.z,self.f,self.l)
        self.assertEqual(len(predictions),3)
        targets=[(self.parent-self.f,self.l),(self.f-self.parent,self.l)]
        loss, heads=matched_loss(predictions,targets,self.l)
        self.assertEqual(len(set(heads)),2)
        loss.backward()
        for i in heads:
            h=(model.coord_head,*model.extra_coord_heads)[i]
            self.assertTrue(h.weight.grad.isfinite().all())

    def test_validation(self):
        try:
            from pymatgen.core import Structure, Lattice
        except ImportError:
            self.skipTest('pymatgen is installed with requirements-data')
        from models.stage1.validation import validate_generation
        z=[56,22,8,8,8]
        f=[[0,0,0],[.5,.5,.56],[.5,.5,0],[.5,0,.5],[0,.5,.5]]
        source=Structure(Lattice.tetragonal(4,4.2),z,f)
        f[1][2]=.5
        parent=Structure(source.lattice,z,f)
        self.assertTrue(validate_generation(source,parent,.01)['success'])
        self.assertFalse(validate_generation(source,source,.01)['success'])
        f[1]=f[0]
        overlap=Structure(source.lattice,z,f)
        self.assertIn('atomic_overlap',validate_generation(source,overlap,.01)['reasons'])

    def test_noise(self):
        a = augment(self.z,self.f,self.parent,self.l,self.f,self.l,0)
        b = augment(self.z,self.f,self.parent,self.l,self.parent,self.l,1)
        self.assertGreater(a['sigma_angstrom'][1], a['sigma_angstrom'][2])
        torch.testing.assert_close(a['sigma_angstrom'][2],a['sigma_angstrom'][3])
        torch.testing.assert_close(a['frac']+a['delta_target'], self.parent)
        torch.testing.assert_close(a['lattice'], self.l)
        torch.testing.assert_close(b['frac'], self.parent)
        torch.testing.assert_close(b['sigma_angstrom'], torch.zeros(5))


if __name__ == '__main__':
    unittest.main()
