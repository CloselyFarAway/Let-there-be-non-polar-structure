"""Compare three independently trained flow cohorts on a fixed Ricci benchmark."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from .flow import PolarFlow, center, sample
from .lattice import target_strain
from .validation import validate_generation, DEFAULT_MIN_DISTANCE

COHORTS=('dmax_010','dmax_030','smooth_all')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def internal_error(offset, target, lattice):
    """Fixed source site correspondence, centered and unwrapped, in Å."""
    error=(center(offset)-center(target))@lattice
    return float(error.square().sum(-1).mean().sqrt())


DIRECTION_FIELDS=('direction_cosine','direction_angle_deg','magnitude_ratio',
                  'positive_site_rate','oracle_scale','oracle_scaled_rmsd_angstrom',
                  'predicted_displacement_rms_angstrom','active_site_count')


def direction_metrics(offset, target, lattice, z=None, floor=.01):
    """Reference-only diagnostics on unwrapped, fixed-site Cartesian vectors.

    Collective cosine uses all sites. Site rate masks reference motions < floor
    (Å), counts stationary predictions as not positive. Undefined values are
    None rather than perfect direction. Oracle scaling is not a prediction.
    """
    p=center(offset)@lattice
    q=center(target)@lattice
    n=len(p)
    pn,qn=float(p.norm()),float(q.norm())
    dot=float((p*q).sum())
    active=q.norm(dim=-1)>=floor
    count=int(active.sum())
    cos=max(-1.,min(1.,dot/(pn*qn))) if min(pn,qn)>=1e-8 else None
    alpha=max(0.,dot/(pn*pn)) if pn>=1e-8 else 0.
    out=dict(direction_cosine=cos,direction_angle_deg=math.degrees(math.acos(cos)) if cos is not None else None,
             magnitude_ratio=pn/qn if qn>=1e-8 else None,
             positive_site_rate=float(((p*q).sum(-1)[active]>0).float().mean()) if count else None,
             oracle_scale=alpha,oracle_scaled_rmsd_angstrom=float((alpha*p-q).square().sum(-1).mean().sqrt()),
             predicted_displacement_rms_angstrom=pn/math.sqrt(n),active_site_count=count)
    if z is not None:
        out['species_direction']={}
        for a in z.unique():
            mask=(z==a)&active
            if bool(mask.any()):
                pp,qq=p[mask],q[mask]
                den=float(pp.norm()*qq.norm())
                c=max(-1.,min(1.,float((pp*qq).sum())/den)) if den>=1e-12 else None
                out['species_direction'][str(int(a))]=dict(direction_cosine=c,
                    positive_site_rate=float(((pp*qq).sum(-1)>0).float().mean()),active_site_count=int(mask.sum()))
    return out


def scores(rows):
    """Failed generations remain in the attempted denominator."""
    ok=[r for r in rows if r.get('rmsd_angstrom') is not None]
    valid=[r for r in ok if r['nonpolar_geometry_valid']]
    mean=lambda xs:sum(xs)/len(xs) if xs else None
    best=min((r['rmsd_angstrom'] for r in ok),default=None)
    identity=rows[0]['identity_rmsd_angstrom']
    result=dict(attempts=len(rows),finite_candidates=len(ok),
                failed_candidates=len(rows)-len(ok),best_rmsd_angstrom=best,
                mean_rmsd_angstrom=mean([r['rmsd_angstrom'] for r in ok]),
                best_valid_rmsd_angstrom=min((r['rmsd_angstrom'] for r in valid),default=None),
                identity_rmsd_angstrom=identity,
                relative_best_rmsd=(best/identity if best is not None and identity>1e-8 else None),
                mean_strain_error=mean([r['strain_error'] for r in ok]),
                nonpolar_success_rate=len(valid)/len(rows),
                reference_sg_match_rate=sum(r.get('reference_sg_match',False) for r in rows)/len(rows),
                reference_structure_match_rate=sum(r.get('reference_structure_match',False) for r in rows)/len(rows),
                unique_valid_candidates=sum(r.get('unique_valid',False) for r in rows),
                any_valid=bool(valid))
    for k in DIRECTION_FIELDS:
        vals=[r[k] for r in ok if r.get(k) is not None]
        result['mean_'+k]=mean(vals)
        result[k+'_n_candidates']=len(vals)
    best_row=min(ok,key=lambda r:r['rmsd_angstrom']) if ok else {}
    result['best_rmsd_direction_cosine']=best_row.get('direction_cosine')
    result['best_direction_cosine']=max((r['direction_cosine'] for r in ok if r.get('direction_cosine') is not None),default=None)
    result['best_oracle_scaled_rmsd_angstrom']=min((r['oracle_scaled_rmsd_angstrom'] for r in ok if r.get('oracle_scaled_rmsd_angstrom') is not None),default=None)
    result['identity_improvement_rate']=sum(r['rmsd_angstrom']<identity for r in ok)/len(rows)
    return result


def aggregate(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['pair_id']].append(row)
    per_pair=[scores(rs) for rs in groups.values()]
    if not per_pair:
        return dict(n_pairs=0)
    result=dict(n_pairs=len(per_pair),attempts=sum(p['attempts'] for p in per_pair),
                pairs_with_finite_generation=sum(p['finite_candidates']>0 for p in per_pair),
                pairs_with_valid_generation=sum(p['any_valid'] for p in per_pair),
                input_success_rate=sum(p['any_valid'] for p in per_pair)/len(per_pair))
    for k in ('best_rmsd_angstrom','mean_rmsd_angstrom','best_valid_rmsd_angstrom',
              'identity_rmsd_angstrom','relative_best_rmsd','mean_strain_error',
              'nonpolar_success_rate','reference_sg_match_rate','reference_structure_match_rate',
              'unique_valid_candidates','best_rmsd_direction_cosine','best_direction_cosine',
              'best_oracle_scaled_rmsd_angstrom','identity_improvement_rate',
              *('mean_'+k for k in DIRECTION_FIELDS)):
        values=[p[k] for p in per_pair if p[k] is not None]
        result[k]=sum(values)/len(values) if values else None
        result[k+'_n_pairs']=len(values)
    return result


def validate_checkpoints(saved):
    common=None
    for name, ck in saved.items():
        p=ck.get('provenance',{})
        if p.get('cohort')!=name or not p.get('split_sha256') or not p.get('paths_sha256'):
            raise ValueError('checkpoint not from required fixed-split cohort: '+name)
        key=(ck['config'],ck['settings'],p['paths_sha256'],p['split_sha256'],
             p['seed'],p['epochs'],p['lr'])
        if common is None:
            common=key
        elif key!=common:
            raise ValueError('inconsistent model/training configuration across cohorts')


def evaluate_pair(model, saved, pair, cohort, args, out):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
    z=torch.tensor(pair['z'],dtype=torch.long,device=args.device)
    tensor=lambda key:torch.tensor(pair[key],dtype=torch.float32,device=args.device)
    polar,lattice=tensor('polar_frac'),tensor('polar_lattice')
    ref_frac,ref_lattice=tensor('reference_frac'),tensor('reference_lattice')
    reference_offset=center(ref_frac-polar)
    reference_strain=target_strain(lattice,ref_lattice)
    source=Structure(lattice.cpu().numpy(),z.cpu().tolist(),polar.cpu().numpy())
    reference=Structure(ref_lattice.cpu().numpy(),z.cpu().tolist(),ref_frac.cpu().numpy())
    identity=internal_error(torch.zeros_like(polar),reference_offset,lattice)
    # Fixed seed per pair, shared across models; references are not used by sample().
    seed=int.from_bytes(hashlib.sha256((str(args.seed)+':'+pair['pair_id']).encode()).digest()[:8],'big')%(2**63)
    generator=torch.Generator(device=args.device).manual_seed(seed)
    matcher=StructureMatcher(ltol=.05,stol=.1,angle_tol=2,primitive_cell=False,
                             scale=False,attempt_supercell=False,comparator=ElementComparator())
    unique=[]
    rows=[]
    out.mkdir(parents=True,exist_ok=True)
    for i in range(args.candidates):
        r=dict(cohort=cohort,pair_id=pair['pair_id'],mpid=pair['mpid'],formula=pair['formula'],
               polarization=pair['polarization'],polarization_bin=pair['polarization_bin'],
               candidate=i+1,identity_rmsd_angstrom=identity,
               rmsd_angstrom=None,strain_error=None,nonpolar_geometry_valid=False,
               reference_sg_match=False,reference_structure_match=False,unique_valid=False)
        try:
            pred=sample(model,z,polar,lattice,steps=args.steps,
                        noise_scale=saved['settings']['noise_scale'],floor=saved['settings']['floor'],
                        cap_factor=args.cap_factor,strain_limit=args.strain_limit,generator=generator,
                        prior_kind=saved['settings'].get('prior_kind','species'))
            rms=internal_error(pred['offset'],reference_offset,lattice)
            strain=float((pred['strain']-reference_strain).norm())
            if not math.isfinite(rms) or not math.isfinite(strain):
                raise ValueError('nonfinite reconstruction score')
            # Record a finite score even if the later crystallographic checks fail.
            r.update(rmsd_angstrom=rms,strain_error=strain,cap_hits=pred['cap_hits'],
                     strain_cap_hits=pred['strain_cap_hits'])
            r.update(direction_metrics(pred['offset'],reference_offset,lattice,z))
            r['offset_frac_unwrapped']=pred['offset'].cpu().tolist()
            r['relative_log_strain']=pred['strain'].cpu().tolist()
            structure=Structure(pred['lattice'].cpu().numpy(),z.cpu().tolist(),pred['frac'].cpu().numpy())
            path=out/f'candidate_{i+1:03d}.cif'
            structure.to(filename=str(path),fmt='cif')
            exported=Structure.from_file(str(path))
            validation=validate_generation(source,exported,args.symprec,args.min_distance)
            r.update(cif=str(path),validation=validation,nonpolar_geometry_valid=validation['success'],
                     reference_sg_match=(validation.get('output_symmetry') or {}).get('space_group')==pair['reference_sg'])
            # Optional structure-level match is separate from fixed-site RMSD.
            try:
                r['reference_structure_match']=bool(matcher.fit(reference,exported))
                if r['nonpolar_geometry_valid'] and not any(matcher.fit(s,exported) for s in unique):
                    unique.append(exported)
                    r['unique_valid']=True
            except Exception as exc:
                r['structure_match_error']=f'{type(exc).__name__}: {exc}'
        except Exception as exc:
            r['error']=f'{type(exc).__name__}: {exc}'
        rows.append(r)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',type=Path,required=True)
    for name in COHORTS:
        p.add_argument('--'+name.replace('_','-'),type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--candidates',type=int,default=20)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--symprec',type=float,default=None)
    p.add_argument('--min-distance',type=float,default=DEFAULT_MIN_DISTANCE)
    p.add_argument('--cap-factor',type=float,default=1.5)
    p.add_argument('--strain-limit',type=float,default=.30)
    a=p.parse_args()
    if min(a.candidates,a.steps,a.threads)<1 or not math.isfinite(a.cap_factor) or a.cap_factor<0 or not 0<a.strain_limit<1:
        p.error('invalid generation settings')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output directory is not empty')
    torch.set_num_threads(a.threads)
    bench=json.loads(a.benchmark.read_text(encoding='utf-8'))
    pairs=bench['pairs']
    if not pairs or len({p['pair_id'] for p in pairs})!=len(pairs):
        raise ValueError('empty or duplicate benchmark pairs')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+',r['pair_id']) for r in pairs):
        raise ValueError('unsafe pair ID')
    if a.symprec is None:
        a.symprec=bench['provenance']['symprec']
    if a.symprec!=bench['provenance']['symprec'] or not math.isfinite(a.symprec) or a.symprec<=0:
        raise ValueError('generation and benchmark endpoint symprec must agree')
    if not math.isfinite(a.min_distance) or a.min_distance<=0:
        p.error('invalid min distance')
    selected=[name for name in COHORTS if getattr(a,name) is not None]
    if not selected:
        p.error('provide at least one cohort checkpoint')
    saved={name:torch.load(getattr(a,name),map_location=a.device,weights_only=True) for name in selected}
    validate_checkpoints(saved)
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in selected:
        ck=saved[name]
        model=PolarFlow(**ck['config']).to(a.device).eval()
        model.load_state_dict(ck['model'])
        for pair in pairs:
            result=evaluate_pair(model,ck,pair,name,a,a.out/name/pair['pair_id'])
            rows.extend(result)
            print(name,pair['mpid'],scores(result),flush=True)
    summary={}
    for name in selected:
        subset=[r for r in rows if r['cohort']==name]
        summary[name]={'all':aggregate(subset)}
        for b in ('low','medium','high'):
            summary[name][b]=aggregate([r for r in subset if r['polarization_bin']==b])
    report=dict(provenance=dict(benchmark_sha256=sha(a.benchmark),
                    checkpoints={name:sha(getattr(a,name)) for name in selected},
                    training_settings={name:saved[name]['settings'] for name in selected},
                    checkpoint_epochs={name:saved[name]['epoch'] for name in selected},
                    checkpoint_selection={name:saved[name].get('selection') for name in selected},
                    direction_definition='fixed-site unwrapped Cartesian; site target floor 0.01 Å; oracle is reference-only',
                    seed=a.seed,candidates=a.candidates,steps=a.steps,symprec=a.symprec,
                    min_distance=a.min_distance,cap_factor=a.cap_factor,strain_limit=a.strain_limit,
                    rmsd_definition='centered fixed-site internal displacement in polar lattice; strain separate',
                    matcher=dict(ltol=.05,stol=.1,angle_tol=2,scale=False,primitive_cell=False),
                    note='development benchmark; symmetry and geometry are not proof of valid physical parent'),
                summary=summary,candidates=rows)
    (a.out/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    fields=['cohort','pair_id','mpid','formula','polarization','polarization_bin','candidate',
            'rmsd_angstrom','identity_rmsd_angstrom','strain_error','nonpolar_geometry_valid',
            'reference_sg_match','reference_structure_match','unique_valid','cap_hits','strain_cap_hits','cif','error',*DIRECTION_FIELDS]
    with (a.out/'candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows)
    fields=['cohort','pair_id','mpid','formula','polarization','polarization_bin']+list(scores(rows[:a.candidates]))
    with (a.out/'pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for name in selected:
            for pair in pairs:
                rs=[r for r in rows if r['cohort']==name and r['pair_id']==pair['pair_id']]
                w.writerow(dict(**{k:rs[0][k] for k in fields[:6]},**scores(rs)))
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
