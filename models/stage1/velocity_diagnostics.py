"""Signed velocity projections; exact identities in the fixed metric."""
import torch
from .deformation_metric import sub, scale


def vector_metrics(v,u,floor=1e-8):
    v,u=v.double().flatten(),u.double().flatten()
    error=float((v-u).square().sum())
    pn,qn=float(v.norm()),float(u.norm())
    row=dict(error2=error,predicted_speed=pn,target_speed=qn,
             longitudinal2=None,transverse2=None,cosine=None,
             speed_ratio=None,projection_ratio=None,negative_projection=None,closure=None)
    if qn<floor:
        return row
    n=u/qn
    a=float(torch.dot(v,n))
    longitudinal=(a-qn)**2
    transverse=float((v-a*n).square().sum())
    row.update(longitudinal2=longitudinal,transverse2=transverse,
               cosine=max(-1.,min(1.,a/pn)) if pn>=floor else None,
               speed_ratio=pn/qn,projection_ratio=a/qn,negative_projection=a<0,
               closure=error-longitudinal-transverse)
    return row


def velocity_metrics(metric,v,u,z=None,floor=1e-8):
    result={c:vector_metrics(metric.embed(v,c),metric.embed(u,c),floor)
            for c in ('joint','coordinate','strain')}
    if z is not None:
        p=v[0].double()@metric.lattice
        q=u[0].double()@metric.lattice
        result['species']={str(int(a)):vector_metrics(
            p[z==a]/(int((z==a).sum())**.5*metric.ell),
            q[z==a]/(int((z==a).sum())**.5*metric.ell),floor) for a in z.unique()}
    return result


def split_defect(metric,defect,direction,floor=1e-8):
    """Signed parallel/perpendicular vectors, not just squared magnitudes."""
    denom=metric.inner(direction,direction)
    if denom<floor**2:
        return None
    parallel=scale(direction,metric.inner(defect,direction)/denom)
    return parallel,sub(defect,parallel)


def flow_complexity(metric,velocities,z):
    """GT-free velocity total variation along recorded Euler/solver states."""
    if len(velocities)<2:
        return None
    cart=torch.stack([v[0].double()@metric.lattice for v in velocities])
    variation=(cart[1:]-cart[:-1]).norm(dim=-1).sum(0)
    strain=sum(float((b[1]-a[1]).double().norm()) for a,b in zip(velocities,velocities[1:]))
    return dict(site=variation.cpu().tolist(),strain=strain,
                species={str(int(a)):float(variation[z==a].mean()) for a in z.unique()})
