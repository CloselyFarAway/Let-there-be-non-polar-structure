"""Deterministic nonlinear suffix attribution and optional tangent probes."""
import torch
from .deformation_metric import add,sub,scale
from .velocity_diagnostics import split_defect
from .flow import center


def integrate(step,state,start,stop,record=False):
    states=[state]
    raw=[]
    hits=[0,0]
    for i in range(start,stop):
        state,pre,a,b=step(state,i)
        hits[0]+=int(a)
        hits[1]+=int(b)
        if record:
            states.append(state)
            raw.append(pre)
    return dict(endpoint=state,states=states if record else None,
                raw=raw if record else None,cap_hits=hits[0],strain_hits=hits[1])


def describe(metric,state,z):
    u,e=state
    d=u.double()@metric.lattice
    return dict(offset_frac=u.cpu().tolist(),log_strain=e.cpu().tolist(),
                norm=metric.norm(state),**metric.raw(state),
                species_destination_rms={str(int(a)):float(d[z==a].square().sum(-1).mean().sqrt())
                                         for a in z.unique()})


def attribute(step,reference,actual_initial,actual_endpoint,boundaries,metric,z,
              tangent_eps=None,source_transport=False,instantaneous=None):
    """Exact vector closure using the very same absolute-time step maps.

    With tangent_eps, central differences of the suffix map transport the
    *window secant* parallel/perp defect. This is a first-order diagnostic,
    not instantaneous velocity attribution. Species sources are centered
    masks (gauge compensation changes other sites).
    """
    S=len(reference)-1
    if instantaneous is not None and (tangent_eps is None or len(boundaries)!=S+1 or len(instantaneous)!=S):
        raise ValueError('instantaneous transport requires every Euler step and tangent epsilon')
    if boundaries[0]!=0 or boundaries[-1]!=S or any(b<=a for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError('invalid restart partition')
    suffix={S:reference[S]}
    for j in boundaries[:-1]:
        suffix[j]=integrate(step,reference[j],j,S)['endpoint']
    initial=sub(actual_endpoint,suffix[0])
    # actual_endpoint is the full rollout from actual_initial. Verify caller
    # supplies matched map; initial contribution must be zero for equal starts.
    initial_mismatch=sub(actual_initial,reference[0])
    delta=sub(actual_endpoint,reference[-1])
    total=initial
    unprop=scale(delta,0.)
    tangent_total=scale(delta,0.)
    rows=[]
    denom=metric.inner(delta,delta)
    def share(c):
        return metric.inner(c,delta)/denom if denom>1e-16 else None
    def response(base,d,j):
        if metric.norm(d)==0:
            return scale(d,0.)
        plus=integrate(step,add(base,scale(d,tangent_eps)),j,S)['endpoint']
        minus=integrate(step,sub(base,scale(d,tangent_eps)),j,S)['endpoint']
        return scale(sub(plus,minus),1/(2*tangent_eps))
    for a,b in zip(boundaries,boundaries[1:]):
        c=sub(suffix[a],suffix[b])
        total=add(total,c)
        local=sub(integrate(step,reference[a],a,b)['endpoint'],reference[b])
        unprop=add(unprop,local)
        row=dict(start_step=a,end_step=b,contribution=describe(metric,c,z),
                 local_defect=describe(metric,local,z),signed_share=share(c),
                 restart_start=describe(metric,suffix[a],z),restart_end=describe(metric,suffix[b],z))
        if tangent_eps is not None:
            response_all=response(reference[b],local,b)
            tangent_total=add(tangent_total,response_all)
            row['tangent_full']=describe(metric,response_all,z)
            row['tangent_relative_error']=metric.norm(sub(response_all,c))/metric.norm(c) if metric.norm(c)>1e-8 else None
            parts=split_defect(metric,local,sub(reference[b],reference[a]))
            if parts is not None:
                par,perp=(response(reference[b],d,b) for d in parts)
                row['tangent_secant_parallel']=describe(metric,par,z)
                row['tangent_secant_perpendicular']=describe(metric,perp,z)
                row['tangent_split_closure']=metric.norm(sub(add(par,perp),response_all))
            if instantaneous is not None:
                # Exactly split the local Euler defect: h*(v-u), the
                # conditional path quadrature residual, and post-step projection.
                v,u=instantaneous[a]
                pre=add(reference[a],scale(v,1/S))
                tangent_defect=scale(sub(v,u),1/S)
                quad=sub(add(reference[a],scale(u,1/S)),reference[b])
                projection=sub(integrate(step,reference[a],a,b)['endpoint'],pre)
                parts=split_defect(metric,tangent_defect,u)
                vectors={'path_quadrature':quad,'projection':projection}
                if parts is None:
                    vectors['undefined_direction_velocity']=tangent_defect
                else:
                    vectors.update(velocity_parallel=parts[0],velocity_perpendicular=parts[1])
                local_sum=scale(local,0.)
                propagated_sum=scale(local,0.)
                transported={}
                for key,d in vectors.items():
                    local_sum=add(local_sum,d)
                    out=response(reference[b],d,b)
                    propagated_sum=add(propagated_sum,out)
                    transported[key]=dict(injected=describe(metric,d,z),propagated=describe(metric,out,z))
                row['instantaneous_euler_transport']=transported
                row['instantaneous_local_closure']=metric.norm(sub(local_sum,local))
                row['instantaneous_tangent_closure']=metric.norm(sub(propagated_sum,response_all))
            if source_transport:
                sources={}
                source_sum=scale(local,0.)
                for elem in z.unique():
                    mask=(z==elem)[:,None]
                    d=center(local[0]*mask),torch.zeros_like(local[1])
                    out=response(reference[b],d,b)
                    sources[str(int(elem))]=describe(metric,out,z)
                    source_sum=add(source_sum,out)
                out=response(reference[b],(torch.zeros_like(local[0]),local[1]),b)
                sources['strain']=describe(metric,out,z)
                source_sum=add(source_sum,out)
                row['tangent_sources']=sources
                row['source_split_closure']=metric.norm(sub(source_sum,response_all))
        rows.append(row)
    result=dict(endpoint_error=describe(metric,delta,z),initial_mismatch=describe(metric,initial_mismatch,z),
                initial_contribution=describe(metric,initial,z),initial_signed_share=share(initial),
                closure=metric.norm(sub(total,delta)),windows=rows,
                unpropagated=describe(metric,unprop,z),
                unpropagated_plus_initial_error=metric.norm(sub(add(unprop,initial),delta)))
    def comparison(x):
        y=add(x,initial)
        n=metric.norm(delta)
        m=metric.norm(y)
        return dict(cosine=metric.inner(y,delta)/(m*n) if min(m,n)>1e-8 else None,
                    relative_error=metric.norm(sub(y,delta))/n if n>1e-8 else None,
                    norm_ratio=m/n if n>1e-8 else None)
    result['unpropagated_comparison']=comparison(unprop)
    if tangent_eps is not None:
        result['tangent_comparison']=comparison(tangent_total)
        result['tangent_sum']=describe(metric,tangent_total,z)
        result['tangent_plus_initial_error']=metric.norm(sub(add(tangent_total,initial),delta))
    return result
