"""Fixed-reference deformation metric. States are (U, E) tensor pairs."""
import math
import torch


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def sub(a,b):
    return a[0]-b[0],a[1]-b[1]


def scale(a,s):
    return a[0]*s,a[1]*s


class DeformationMetric:
    def __init__(self,lattice,ell=1.,gamma=1.):
        if not all(math.isfinite(x) and x>0 for x in (ell,gamma)):
            raise ValueError('ell and gamma must be positive and finite')
        self.lattice=lattice.double()
        self.ell,self.gamma=ell,gamma

    def embed(self,state,component='joint'):
        u,e=state
        cart=(u.double()@self.lattice).flatten()/(math.sqrt(len(u))*self.ell)
        strain=e.double().flatten()*math.sqrt(self.gamma)
        if component=='coordinate':
            return cart
        if component=='strain':
            return strain
        if component!='joint':
            raise ValueError('unknown component')
        return torch.cat((cart,strain))

    def inner(self,a,b,component='joint'):
        return float(torch.dot(self.embed(a,component),self.embed(b,component)))

    def norm(self,a,component='joint'):
        return float(self.embed(a,component).norm())

    def raw(self,a):
        u,e=a
        d=u.double()@self.lattice
        return dict(internal_rms_angstrom=float(d.square().sum(-1).mean().sqrt()),
                    strain_frobenius=float(e.double().norm()))

    def path_metrics(self,states,times):
        if len(states)!=len(times) or len(states)<2:
            raise ValueError('invalid path')
        dts=[b-a for a,b in zip(times,times[1:])]
        if min(dts)<=0:
            raise ValueError('nonincreasing grid')
        deltas=[sub(b,a) for a,b in zip(states,states[1:])]
        chord=sub(states[-1],states[0])
        result={}
        for c in ('joint','coordinate','strain'):
            norms=[self.norm(d,c) for d in deltas]
            action=sum(n*n/h for n,h in zip(norms,dts))
            length=sum(norms)
            chord_norm=self.norm(chord,c)
            result[c]=dict(action=action,length=length,chord=chord_norm,
                           excess_action=action-chord_norm**2/sum(dts),
                           length_over_chord=length/chord_norm if chord_norm>1e-12 else None)
        return result


def centered_covariance(scales):
    """Atom-major Cartesian covariance: (P diag(s^2) P) tensor I3."""
    s=scales.double()
    n=len(s)
    p=torch.eye(n,dtype=s.dtype,device=s.device)-1/n
    return torch.kron((p*s.square()[None,:])@p,torch.eye(3,dtype=s.dtype,device=s.device))
