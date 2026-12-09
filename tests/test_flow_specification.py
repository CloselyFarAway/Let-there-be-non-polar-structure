import io
import json
import math
from types import SimpleNamespace
import unittest
import torch

from models.stage1.flow import PolarFlow,Trajectory,conditional_state,noise_draw,center,bound_offset,flow_step,rollout,sample
from models.stage1.lattice import target_strain,deform
from models.stage1.deformation_metric import DeformationMetric,centered_covariance,sub
from models.stage1.velocity_diagnostics import vector_metrics
from models.stage1.contraction import quotient
from models.stage1.path_attribution import attribute,integrate
from models.stage1.audit_flow import audit_path,select_audit_paths


class SpecificationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.z=torch.tensor([11,17,17])
        self.l=torch.tensor([[4.,.2,0.],[0.,3.9,.1],[0.,0.,4.1]],dtype=torch.float64)
        f=torch.tensor([[0.,0.,0.],[.5,.5,.5],[.2,.2,.6]],dtype=torch.float64)
        d=center(torch.tensor([[.02,.01,0.],[-.01,0.,0.],[0.,0.,.02]],dtype=f.dtype))
        self.path=Trajectory(self.z,torch.stack([f,f+.4*d,f+d]),
                        torch.stack([self.l,self.l*1.003,self.l*1.01]),torch.tensor([0.,.4,1.],dtype=f.dtype))
        self.model=PolarFlow(hidden=8,layers=1,frequencies=2).double().eval()
        self.metric=DeformationMetric(self.l,ell=1.2,gamma=.7)
        self.xi=noise_draw(self.z,self.l,torch.tensor([.2,.4,.4],dtype=f.dtype),
                          generator=torch.Generator().manual_seed(4))
        self.zero=torch.zeros(3,3,dtype=f.dtype)

    def test_metric_basis_and_lattice(self):
        u,e=self.path.offsets[-1],self.path.strains[-1]
        b=self.l.new_tensor([[1,1,0],[0,1,0],[0,0,1]])
        lp=b@self.l
        c=torch.linalg.cholesky(self.l@self.l.T)
        cp=torch.linalg.cholesky(lp@lp.T)
        o=torch.linalg.solve(cp,b@c)
        other=DeformationMetric(lp,1.2,.7)
        self.assertAlmostEqual(self.metric.norm((u,e)),other.norm((u@torch.linalg.inv(b),o@e@o.T)),places=12)
        torch.testing.assert_close(target_strain(self.l,deform(self.l,e)),e,atol=1e-12,rtol=1e-10)
        self.assertGreater(float(torch.linalg.det(deform(self.l,e))),0.)

    def test_covariance_and_conditional_derivative(self):
        s=self.l.new_tensor([.2,.4,.4])
        c=centered_covariance(s)
        self.assertAlmostEqual(float(c.trace()),3*(1-1/len(s))*float(s.square().sum()),places=12)
        self.assertEqual(int(torch.linalg.matrix_rank(c)),6)
        torch.testing.assert_close(c@torch.ones(9,dtype=s.dtype),torch.zeros(9,dtype=s.dtype),atol=1e-12,rtol=0)
        g=torch.Generator().manual_seed(9)
        g2=torch.Generator().manual_seed(9)
        u=noise_draw(self.z,self.l,s,1.,0.,g,'uniform')
        expected=center(torch.linalg.solve(self.l.T,(torch.randn((3,3),dtype=s.dtype,generator=g2)*s.square().mean().sqrt()).T).T)
        torch.testing.assert_close(u,expected)
        for eps in (0.,.05):
            for kind in ('archive','linear'):
                x,v=conditional_state(self.path,.2,self.xi,eps,kind)
                y,_=conditional_state(self.path,.200001,self.xi,eps,kind)
                for a,b,c in zip(x,y,v):
                    torch.testing.assert_close((b-a)/.000001,c,atol=1e-9,rtol=1e-7)
                x,_=conditional_state(self.path,1.,self.xi,eps,kind)
                torch.testing.assert_close(x[0],self.path.offsets[-1]+eps*self.xi)

    def test_velocity_decomposition(self):
        u=self.l.new_tensor([1.,0.])
        for v in ([2.,0.],[-1.,0.],[0.,1.],[0.,0.]):
            row=vector_metrics(self.l.new_tensor(v),u)
            self.assertAlmostEqual(row['error2'],row['longitudinal2']+row['transverse2'],places=12)
        self.assertEqual(vector_metrics(-u,u)['transverse2'],0.)
        self.assertTrue(vector_metrics(-u,u)['negative_projection'])
        self.assertIsNone(vector_metrics(u,0*u)['longitudinal2'])
        self.assertIsNone(vector_metrics(0*u,u)['cosine'])

    def test_oracle_contraction_and_solver_order(self):
        q=self.path.offsets[-1]
        for eps in (0.,.05):
            def field(x,e,t):
                sig=1-(1-eps)*t
                return q-(1-eps)*(x-t*q)/sig,torch.zeros_like(e)
            state=(self.xi,self.zero)
            step=lambda x,i:flow_step(field,x,i,8,self.l,None,None)
            result=integrate(step,state,0,8,True)
            torch.testing.assert_close(result['endpoint'][0],q+eps*self.xi,atol=1e-12,rtol=1e-10)
            y=(2*self.xi,self.zero)
            m=quotient(self.metric,state,y,field(*state,0.),field(*y,0.))
            self.assertAlmostEqual(m['mu'],-(1-eps),places=12)
        def smooth(x,e,t):
            return x,torch.zeros_like(e)
        errors={}
        for solver in ('euler','heun','rk4'):
            step=lambda x,i:flow_step(smooth,x,i,8,self.l,None,None,solver)
            out=integrate(step,(self.xi,self.zero),0,8)['endpoint']
            errors[solver]=float((out[0]-math.e*self.xi).norm())
        self.assertGreater(errors['euler'],errors['heun'])
        self.assertGreater(errors['heun'],errors['rk4'])

    def test_nonlinear_attribution_initial_and_projection(self):
        ref=[conditional_state(self.path,i/8,self.xi)[0] for i in range(9)]
        def field(x,e,t):
            return center(x.square()+.1*t),.1*e+self.zero
        caps=self.l.new_full((3,),.02)
        step=lambda x,i:flow_step(field,x,i,8,self.l,caps,.30)
        initial=(bound_offset(ref[0][0],self.l,caps)[0],ref[0][1])
        actual=integrate(step,initial,0,8)['endpoint']
        r=attribute(step,ref,initial,actual,[0,2,4,6,8],self.metric,self.z,.05,True)
        self.assertLess(r['closure'],1e-12)
        self.assertGreater(r['initial_mismatch']['norm'],0.)
        shares=[w['signed_share'] for w in r['windows']]
        self.assertAlmostEqual(sum(shares)+r['initial_signed_share'],1.,places=10)
        self.assertIn('tangent_sources',r['windows'][0])

    def test_instantaneous_euler_partition(self):
        refs,targets=zip(*(conditional_state(self.path,i/4,self.xi) for i in range(5)))
        def field(x,e,t):
            return center(x.square()),e*.1
        step=lambda x,i:flow_step(field,x,i,4,self.l,None,None)
        actual=integrate(step,refs[0],0,4)['endpoint']
        r=attribute(step,refs,refs[0],actual,list(range(5)),self.metric,self.z,.05,
                    instantaneous=[(field(*refs[i],i/4),targets[i]) for i in range(4)])
        self.assertLess(r['closure'],1e-12)
        for w in r['windows']:
            self.assertLess(w['instantaneous_local_closure'],1e-12)
            self.assertIn('instantaneous_euler_transport',w)

    def test_legacy_euler_exact(self):
        model=self.model;p=self.path
        h=model.polar_context(p.z,p.polar,p.lattice)
        rms,m=model.scales(h,p.z)
        caps=(m+.01)*5
        x,_=bound_offset(self.xi,self.l,caps)
        e=self.zero.clone()
        for i in range(8):
            vx,ve=model(p.z,p.polar,self.l,x,e,i/8,h)
            x=center(x+vx/8)
            e=e+ve/8
            x,_=bound_offset(x,self.l,caps)
            e=e/(e.norm()/math.log1p(.30)).clamp_min(1)
        out=rollout(model,p.z,p.polar,self.l,steps=8,cap_factor=5,initial_noise=self.xi)
        torch.testing.assert_close(out['offset'],x,atol=0,rtol=0)
        torch.testing.assert_close(out['strain'],e,atol=0,rtol=0)
        loss,_=model.loss(p,.3,sigma_min=.05,path_kind='linear',prior_kind='uniform')
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            model.loss(p,.3,sigma_min=.05,reconstruction_weight=1.)

    def test_representation_translation_permutation_rotation(self):
        p=self.path
        with torch.no_grad():
            v=self.model(p.z,p.polar,self.l,self.xi,self.zero,.3)
            perm=torch.tensor([2,0,1])
            w=self.model(p.z[perm],p.polar[perm],self.l,self.xi[perm],self.zero,.3)
            torch.testing.assert_close(v[0][perm],w[0],atol=1e-10,rtol=1e-8)
            torch.testing.assert_close(v[1],w[1],atol=1e-10,rtol=1e-8)
            w=self.model(p.z,p.polar+.125,self.l,self.xi,self.zero,.3)
            torch.testing.assert_close(v[0],w[0],atol=1e-10,rtol=1e-8)
            r=self.l.new_tensor([[0,-1,0],[1,0,0],[0,0,1]])
            w=self.model(p.z,p.polar,self.l@r,self.xi,self.zero,.3)
            torch.testing.assert_close(v[0],w[0],atol=1e-10,rtol=1e-8)
            torch.testing.assert_close(v[1],w[1],atol=1e-10,rtol=1e-8)

    def test_audit_partition_selection(self):
        train=[({'path_id':'a'},1),({'path_id':'b'},2)]
        val=[({'path_id':'c'},3),({'path_id':'d'},4)]
        self.assertEqual(select_audit_paths(train,val),val)
        self.assertEqual(select_audit_paths(train,val,'train'),train)
        self.assertEqual(select_audit_paths(train,val,'validation',['d','c']),val[::-1])
        self.assertEqual(select_audit_paths(train,val,'train',limit=1),train[:1])
        for part,ids,limit in [('test',None,0),('validation',['a'],0),
                               ('train',['a','a'],0),('train',['a'],1)]:
            with self.assertRaises(ValueError):
                select_audit_paths(train,val,part,ids,limit)

    def test_audit_smoke_and_no_parameter_update(self):
        args=SimpleNamespace(ell=1.,gamma=1.,cap_factor=5.,unprojected=False,
            strain_limit=.3,steps=4,windows=2,solver='euler',seed=42,candidates=2,
            max_logstrain_norm=10.,tangent_eps=.05,source_transport=False,
            numerical_refinement=2,rmsd_tol=1.,strain_tol=1.,solver_sweep=False)
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        rng=torch.random.get_rng_state().clone()
        f,g=io.StringIO(),io.StringIO()
        r=audit_path(self.model,self.path,dict(path_id='p',mpid='mp-1',formula='NaCl2'),
                     dict(floor=.01,noise_scale=.25),args,f,g)
        self.assertEqual(r['finite'],2)
        self.assertEqual(r['numerical_converged'],2)
        self.assertEqual(len(g.getvalue().splitlines()),5)
        for line in f.getvalue().splitlines():
            row=json.loads(line)
            self.assertLess(row['structural_attribution']['closure'],1e-10)
            self.assertLess(row['numerical']['attribution']['closure'],1e-10)
        for k,v in self.model.state_dict().items():
            torch.testing.assert_close(v,before[k],atol=0,rtol=0)
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))


if __name__=='__main__':
    unittest.main()
