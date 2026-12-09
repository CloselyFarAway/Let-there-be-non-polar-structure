"""Observed directional contraction, not global Lipschitz certificates."""
from itertools import combinations
from .deformation_metric import sub


def quotient(metric,x,y,v,w,component='joint',floor=1e-8):
    d=sub(x,y)
    n=metric.norm(d,component)
    return dict(distance=n,mu=metric.inner(sub(v,w),d,component)/(n*n) if n>=floor else None)


def pairwise_contraction(metric,draws):
    """draws: [(candidate ID, states, velocities)] on the same grid."""
    rows=[]
    for (i,x,v),(j,y,w) in combinations(draws,2):
        if len(x)!=len(y) or len(v)!=len(w) or len(x)!=len(v)+1:
            raise ValueError('different grids')
        for k,(a,b) in enumerate(zip(x,y)):
            row=dict(i=i,j=j,step=k)
            for c in ('joint','coordinate','strain'):
                row[c]=(quotient(metric,a,b,v[k],w[k],c) if k<len(v)
                        else dict(distance=metric.norm(sub(a,b),c),mu=None))
            rows.append(row)
    return rows
