"""Fixed-budget, reference-aware validation only; never updates the model."""
import hashlib
import math

import torch

from .flow import center, sample


def draw_seed(seed, path_id, candidate):
    key=f'{seed}:{path_id}:{candidate}'.encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8],'big') % (2**63)


def eligible_direction(path, floor=.01):
    return float((center(path.offsets[-1])@path.lattice).square().sum(-1).mean().sqrt()) >= floor


@torch.no_grad()
def evaluate_generation(model, paths, settings, *, candidates=10, steps=64,
                        seed=42, cap_factor=5., strain_limit=.30,
                        reference_floor=.01, prediction_floor=1e-8):
    """Macro-average paths with equal K; all attempted draws count in cosine.

    Reference-negligible paths are excluded only from direction selection.
    Stationary/nonfinite predictions on eligible paths score -1.
    RMSD/strain means are finite-only diagnostics; feasibility requires full
    finite coverage. No symmetry tests, reference-fed generation or clustering.
    """
    model.eval()
    if not paths or min(candidates,steps)<1:
        raise ValueError('nonempty validation set and positive generation budget required')
    rows=[]
    for meta,path in paths:
        q=center(path.offsets[-1])@path.lattice
        qnorm=float(q.norm())
        n=len(q)
        eligible=eligible_direction(path,reference_floor)
        draws=[]
        vectors=[]
        for k in range(candidates):
            gen=torch.Generator(device=path.lattice.device).manual_seed(draw_seed(seed,meta['path_id'],k))
            r=dict(candidate=k+1,finite=False,cosine=None,
                   selection_cosine=-1. if eligible else None,rmsd=None,strain_error=None)
            try:
                pred=sample(model,path.z,path.polar,path.lattice,steps=steps,
                            noise_scale=settings['noise_scale'],floor=settings['floor'],
                            cap_factor=cap_factor,strain_limit=strain_limit,generator=gen,
                            prior_kind=settings.get('prior_kind','species'))
                p=center(pred['offset'])@path.lattice
                pn=float(p.norm())
                rms=float((p-q).square().sum(-1).mean().sqrt())
                strain=float((pred['strain']-path.strains[-1]).norm())
                if not all(math.isfinite(x) for x in (pn,rms,strain)) or not bool(torch.isfinite(pred['lattice']).all()):
                    raise FloatingPointError('nonfinite generation')
                r.update(finite=True,rmsd=rms,strain_error=strain,
                         predicted_rms=pn/math.sqrt(n),cap_hits=pred['cap_hits'],
                         strain_cap_hits=pred['strain_cap_hits'])
                if eligible and pn/math.sqrt(n)>=prediction_floor:
                    c=float((p*q).sum())/(pn*qnorm)
                    c=max(-1.,min(1.,c))
                    r.update(cosine=c,selection_cosine=c)
                vectors.append(p.flatten())
            except (FloatingPointError,ValueError) as exc:
                r['error']=f'{type(exc).__name__}: {exc}'
            draws.append(r)
        ok=[r for r in draws if r['finite']]
        mean=lambda xs:sum(xs)/len(xs) if xs else None
        diversity=float(torch.pdist(torch.stack(vectors)).mean()/math.sqrt(n)) if len(vectors)>1 else None
        rows.append(dict(path_id=meta['path_id'],mpid=meta['mpid'],formula=meta['formula'],
                         direction_eligible=eligible,attempts=candidates,finite=len(ok),
                         direction_defined=sum(r['cosine'] is not None for r in draws),
                         direction_score=mean([r['selection_cosine'] for r in draws]) if eligible else None,
                         mean_rmsd=mean([r['rmsd'] for r in ok]),
                         best_rmsd=min((r['rmsd'] for r in ok),default=None),
                         mean_strain_error=mean([r['strain_error'] for r in ok]),
                         mean_pairwise_rmsd=diversity,draws=draws))
    eligible=[r for r in rows if r['direction_eligible']]
    if not eligible:
        raise ValueError('no validation paths with defined reference direction')
    def avg(key):
        xs=[r[key] for r in rows if r[key] is not None]
        return sum(xs)/len(xs) if xs else None
    summary=dict(direction_score=sum(r['direction_score'] for r in eligible)/len(eligible),
                 eligible_paths=len(eligible),excluded_direction_paths=len(rows)-len(eligible),
                 direction_defined=sum(r['direction_defined'] for r in eligible),
                 direction_attempts=len(eligible)*candidates,
                 attempts=len(rows)*candidates,finite=sum(r['finite'] for r in rows),
                 mean_rmsd=avg('mean_rmsd'),best_rmsd=avg('best_rmsd'),
                 mean_strain_error=avg('mean_strain_error'),mean_pairwise_rmsd=avg('mean_pairwise_rmsd'))
    return dict(summary=summary,paths=rows)


def guardrails(baseline, rmsd_factor=1.1, strain_factor=1.1):
    if baseline['finite']!=baseline['attempts']:
        raise ValueError('baseline must have full finite generation coverage')
    if any(not math.isfinite(v) or v<1 for v in (rmsd_factor,strain_factor)):
        raise ValueError('guardrail factors must be finite and >=1')
    return dict(max_mean_rmsd=baseline['mean_rmsd']*rmsd_factor,
                max_mean_strain_error=baseline['mean_strain_error']*strain_factor,
                require_full_finite=True)


def feasible(summary, limits):
    return (summary['finite']==summary['attempts']
            and summary['mean_rmsd'] is not None
            and summary['mean_strain_error'] is not None
            and summary['mean_rmsd']<=limits['max_mean_rmsd']
            and summary['mean_strain_error']<=limits['max_mean_strain_error'])


def selection_key(summary, epoch):
    """Maximize score; exact tie: lower RMSD, strain, earlier epoch."""
    rms=summary['mean_rmsd']
    strain=summary['mean_strain_error']
    return (summary['direction_score'],-rms if rms is not None else -math.inf,
            -strain if strain is not None else -math.inf,-epoch)
