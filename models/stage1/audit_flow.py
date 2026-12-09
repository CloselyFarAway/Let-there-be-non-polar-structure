"""Development-partition audit of fixed conditional crystal flows.

Reference-dependent diagnostics are not deployable prediction features.
Writes streaming draw and contraction JSONL, plus macro path summaries.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch

from .flow import PolarFlow, conditional_state, noise_draw, bound_offset, flow_step
from .train_flow import load_paths, cohort_paths
from .generation_selection import draw_seed
from .deformation_metric import DeformationMetric, sub
from .velocity_diagnostics import velocity_metrics, flow_complexity
from .contraction import pairwise_contraction
from .path_attribution import integrate, attribute, describe


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def average(values):
    xs=[x for x in values if x is not None]
    return sum(xs)/len(xs) if xs else None


def state_json(s):
    return dict(offset_frac=s[0].cpu().tolist(),log_strain=s[1].cpu().tolist())


def append(handle,record):
    handle.write(json.dumps(record,allow_nan=False)+'\n')
    handle.flush()


def path_error(metric,states,reference):
    errors=[metric.raw(sub(x,y)) for x,y in zip(states,reference)]
    def integral(key):
        xs=[e[key]**2 for e in errors]
        return sum((a+b)/2 for a,b in zip(xs,xs[1:]))/(len(xs)-1)
    return dict(internal_mse_integral=integral('internal_rms_angstrom'),
                strain_mse_integral=integral('strain_frobenius'),
                endpoint=errors[-1])


def make_step(field,path,caps,strain_limit,steps,solver):
    return lambda state,i:flow_step(field,state,i,steps,path.lattice,caps,strain_limit,solver)


def summary_draw(row):
    if not row['finite']:
        return None
    a=row['structural_attribution']
    return dict(clean_rmsd=row['clean_error']['endpoint']['internal_rms_angstrom'],
                clean_strain=row['clean_error']['endpoint']['strain_frobenius'],
                conditional_rmsd=row['conditional_error']['endpoint']['internal_rms_angstrom'],
                path_mse=row['conditional_error']['internal_mse_integral'],
                attribution_closure=a['closure'],
                longitudinal2=average([x['teacher']['joint']['longitudinal2'] for x in row['time_diagnostics']]),
                transverse2=average([x['teacher']['joint']['transverse2'] for x in row['time_diagnostics']]),
                conditional_cosine=average([x['teacher']['joint']['cosine'] for x in row['time_diagnostics']]),
                unpropagated_relative_error=a['unpropagated_comparison']['relative_error'],
                transported_relative_error=a.get('tangent_comparison',{}).get('relative_error'),
                numerical_rmsd=row.get('numerical',{}).get('coarse_discrepancy',{}).get('internal_rms_angstrom'),
                numerical_converged=row.get('numerical',{}).get('converged'))


@torch.no_grad()
def audit_path(model,path,meta,settings,args,draw_file,contraction_file):
    metric=DeformationMetric(path.lattice,args.ell,args.gamma)
    h=model.polar_context(path.z,path.polar,path.lattice)
    rms,maximum=model.scales(h,path.z)
    caps=(maximum+settings['floor'])*args.cap_factor if args.cap_factor and not args.unprojected else None
    strain_limit=None if args.unprojected else args.strain_limit
    sigma_min=settings.get('sigma_min',0.)
    path_kind=settings.get('path_kind','archive')
    prior_kind=settings.get('prior_kind','species')
    times=[i/args.steps for i in range(args.steps+1)]
    boundaries=[i*args.steps//args.windows for i in range(args.windows+1)]
    clean=[path.at(t)[:2] for t in times]
    # Independently measure whether archive vs linear in this chart differ.
    linear=[(t*path.offsets[-1],t*path.strains[-1]) for t in times]
    archive_vs_linear=path_error(metric,linear,clean)
    def field(u,e,t):
        if not torch.isfinite(u).all() or not torch.isfinite(e).all():
            raise FloatingPointError('nonfinite solver stage')
        # Diagnostic safety failure, not a hidden projection or fitted bound.
        if float(e.norm())>args.max_logstrain_norm:
            raise FloatingPointError('diagnostic strain safety limit exceeded')
        v=model(path.z,path.polar,path.lattice,u,e,t,h)
        if not all(bool(torch.isfinite(x).all()) for x in v):
            raise FloatingPointError('nonfinite velocity')
        return v
    step=make_step(field,path,caps,strain_limit,args.steps,args.solver)
    records=[]
    generated_count=0
    time_records=[]
    window_records=[]
    contraction_draws=[]
    for k in range(args.candidates):
        seed=draw_seed(args.seed,meta['path_id'],k)
        record=dict(path_id=meta['path_id'],mpid=meta['mpid'],formula=meta['formula'],
                    candidate=k+1,seed=seed,generated=False,finite=False,
                    predicted_rms_scale=rms.cpu().tolist(),predicted_maximum_scale=maximum.cpu().tolist(),
                    displacement_caps=caps.cpu().tolist() if caps is not None else None)
        try:
            xi=noise_draw(path.z,path.lattice,rms,settings['noise_scale'],
                          settings['floor'],torch.Generator(device=path.lattice.device).manual_seed(seed),prior_kind)
            refs,targets=zip(*(conditional_state(path,t,xi,sigma_min,path_kind) for t in times))
            # Source depends only on polar geometry and the sampled prior.
            initial=(xi,torch.zeros_like(path.lattice))
            initial_hit=False
            if caps is not None:
                u,initial_hit=bound_offset(initial[0],path.lattice,caps)
                initial=(u,initial[1])
            result=integrate(step,initial,0,args.steps,True)
            states=result['states']
            record.update(generated=True,initial_noise=xi.cpu().tolist(),
                          actual_initial=state_json(initial),endpoint=state_json(states[-1]),
                          clean_endpoint_error=metric.raw(sub(states[-1],clean[-1])),
                          cap_hits=result['cap_hits']+int(initial_hit),strain_cap_hits=result['strain_hits'])
            velocities=[field(*s,t) for s,t in zip(states[:-1],times[:-1])]
            teacher=[field(*s,t) for s,t in zip(refs[:-1],times[:-1])]
            rows=[]
            for j,t in enumerate(times[:-1]):
                rows.append(dict(step=j,t=t,teacher=velocity_metrics(metric,teacher[j],targets[j],path.z),
                                 on_policy=velocity_metrics(metric,velocities[j],targets[j],path.z),
                                 path_error=metric.raw(sub(states[j],refs[j])),
                                 projection_correction=metric.raw(sub(states[j+1],result['raw'][j]))))
            record.update(initial_noise=xi.cpu().tolist(),actual_initial=state_json(initial),
                          initial_cap_hit=initial_hit,cap_hits=result['cap_hits']+int(initial_hit),
                          strain_cap_hits=result['strain_hits'],
                          states=[state_json(s) for s in states],
                          reference_states=[state_json(s) for s in refs],
                          target_velocities=[state_json(s) for s in targets[:-1]],
                          teacher_velocities=[state_json(s) for s in teacher],
                          on_policy_velocities=[state_json(s) for s in velocities],
                          pre_projection_states=[state_json(s) for s in result['raw']],
                          time_diagnostics=rows,action=metric.path_metrics(states,times),
                          reference_action=metric.path_metrics(refs,times),
                          flow_complexity=flow_complexity(metric,velocities,path.z),
                          clean_error=path_error(metric,states,clean),
                          conditional_error=path_error(metric,states,refs),
                          terminal_spread=metric.raw(sub(refs[-1],clean[-1])),
                          structural_attribution=attribute(step,refs,initial,states[-1],
                              boundaries,metric,path.z,args.tangent_eps,args.source_transport,
                              list(zip(teacher,targets[:-1])) if getattr(args,'instantaneous_transport',False) else None))
            # Core finite result counts separately from optional numerical diagnostics.
            record['finite']=True
            contraction_draws.append((k+1,states,velocities))
        except (FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
            record['error']=f'{type(exc).__name__}: {exc}'
        if record['finite'] and args.numerical_refinement:
            try:
                # Same actual initial state and same field, including any declared
                # projection policy. With projections this is algorithm discrepancy.
                n=args.steps*args.numerical_refinement
                r1=integrate(make_step(field,path,caps,strain_limit,n,'heun'),initial,0,n)
                r2=integrate(make_step(field,path,caps,strain_limit,2*n,'heun'),initial,0,2*n,True)
                gap=metric.raw(sub(r1['endpoint'],r2['endpoint']))
                converged=(gap['internal_rms_angstrom']<=args.rmsd_tol and
                           gap['strain_frobenius']<=args.strain_tol)
                numerical=dict(reference_solver='heun',reference_steps=2*n,
                               refinement_gap=gap,converged=converged,
                               coarse_discrepancy=metric.raw(sub(states[-1],r2['endpoint'])),
                               projected_algorithm=bool(caps is not None or strain_limit is not None),
                               reference_endpoint=state_json(r2['endpoint']),
                               reference_cap_hits=r2['cap_hits'],reference_strain_hits=r2['strain_hits'])
                if converged:
                    grid=r2['states'][::2*args.numerical_refinement]
                    numerical['attribution']=attribute(step,grid,initial,states[-1],
                        boundaries,metric,path.z,args.tangent_eps,args.source_transport)
                record['numerical']=numerical
            except (FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
                record['numerical']=dict(converged=False,error=f'{type(exc).__name__}: {exc}')
        if record['finite'] and args.solver_sweep:
            sweep=[]
            # Equal nominal field-evaluation budgets (step evaluations only).
            for budget in (8,16,32,64,128,256):
                for solver,cost in (('euler',1),('heun',2),('rk4',4)):
                    n=budget//cost
                    row=dict(solver=solver,steps=n,nfe=budget,finite=False)
                    try:
                        r=integrate(make_step(field,path,caps,strain_limit,n,solver),initial,0,n)
                        row.update(finite=True,endpoint=state_json(r['endpoint']),
                                   clean_error=metric.raw(sub(r['endpoint'],clean[-1])),
                                   base_difference=metric.raw(sub(r['endpoint'],states[-1])),
                                   cap_hits=r['cap_hits'],strain_hits=r['strain_hits'])
                        if record.get('numerical',{}).get('converged'):
                            row['reference_difference']=metric.raw(sub(r['endpoint'],r2['endpoint']))
                    except (FloatingPointError,ValueError,torch.linalg.LinAlgError) as exc:
                        row['error']=f'{type(exc).__name__}: {exc}'
                    sweep.append(row)
            record['solver_sweep']=sweep
        append(draw_file,record)
        generated_count+=int(record['generated'])
        records.append(summary_draw(record))
        if record['finite']:
            time_records.append(record['time_diagnostics'])
            window_records.append(record['structural_attribution']['windows'])
    contraction=pairwise_contraction(metric,contraction_draws)
    for row in contraction:
        append(contraction_file,dict(path_id=meta['path_id'],t=times[row['step']],**row))
    by_time=[]
    for j,t in enumerate(times):
        group=[r for r in contraction if r['step']==j]
        by_time.append(dict(t=t,pairs=len(group),**{
            c:dict(mean_distance=average([r[c]['distance'] for r in group]),
                   mean_mu=average([r[c]['mu'] for r in group]),
                   defined_mu=sum(r[c]['mu'] is not None for r in group),
                   negative_mu_rate=average([float(r[c]['mu']<0) for r in group if r[c]['mu'] is not None]))
            for c in ('joint','coordinate','strain')}))
    ok=[r for r in records if r is not None]
    time_summary=[]
    for j,t in enumerate(times[:-1]):
        group=[r[j] for r in time_records]
        time_summary.append(dict(t=t,finite=len(group),**{mode:{c:{key:average([r[mode][c][key] for r in group]) for key in ('error2','longitudinal2','transverse2','cosine','speed_ratio','projection_ratio','negative_projection','closure')} for c in ('joint','coordinate','strain')} for mode in ('teacher','on_policy')}))
    window_summary=[]
    for j,(lo,hi) in enumerate(zip(boundaries,boundaries[1:])):
        group=[r[j] for r in window_records]
        window_summary.append(dict(start_step=lo,end_step=hi,finite=len(group),
            mean_contribution_norm=average([r['contribution']['norm'] for r in group]),
            mean_local_defect_norm=average([r['local_defect']['norm'] for r in group]),
            mean_signed_share=average([r['signed_share'] for r in group]),
            mean_tangent_relative_error=average([r.get('tangent_relative_error') for r in group])))
    result=dict(path_id=meta['path_id'],mpid=meta['mpid'],formula=meta['formula'],
                atoms=len(path.z),attempts=args.candidates,generated=generated_count,finite=len(ok),
                archive_vs_linear=archive_vs_linear,contraction=by_time,time_summary=time_summary,
                window_summary=window_summary,
                mean={key:average([r[key] for r in ok]) for key in ok[0]} if ok else {},
                numerical_attempts=len(ok) if args.numerical_refinement else 0,
                numerical_converged=sum(r['numerical_converged'] is True for r in ok))
    return result


def select_audit_paths(train, validation, partition='validation', path_ids=None, limit=0):
    """Select within the fixed cohort partition; never expose test data."""
    if partition not in ('train','validation') or limit<0:
        raise ValueError('invalid development partition or limit')
    paths=train if partition=='train' else validation
    if path_ids and limit:
        raise ValueError('path IDs and prefix limit are mutually exclusive')
    if path_ids:
        if len(set(path_ids))!=len(path_ids):
            raise ValueError('duplicate path ID')
        index={meta['path_id']:(meta,path) for meta,path in paths}
        missing=[i for i in path_ids if i not in index]
        if missing:
            raise ValueError('path ID not in selected cohort partition: '+', '.join(missing))
        paths=[index[i] for i in path_ids]
    elif limit:
        paths=paths[:limit]
    if not paths:
        raise ValueError('empty audit selection')
    return paths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('paths','split','checkpoint','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cohort',choices=['dmax_010','dmax_030','smooth_all'],default='dmax_030')
    p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--candidates',type=int,default=10)
    p.add_argument('--steps',type=int,default=64)
    p.add_argument('--windows',type=int,default=8)
    p.add_argument('--solver',choices=['euler','heun','rk4'],default='euler')
    p.add_argument('--cap-factor',type=float,default=5.)
    p.add_argument('--strain-limit',type=float,default=.30)
    p.add_argument('--unprojected',action='store_true')
    p.add_argument('--ell',type=float,default=1.)
    p.add_argument('--gamma',type=float,default=1.)
    p.add_argument('--max-logstrain-norm',type=float,default=10.)
    p.add_argument('--numerical-refinement',type=int,default=0,help='0 skips refined Heun comparison; >=2 enables convergence audit')
    p.add_argument('--rmsd-tol',type=float,default=.001)
    p.add_argument('--strain-tol',type=float,default=.001)
    p.add_argument('--solver-sweep',action='store_true')
    p.add_argument('--tangent-eps',type=float,help='optional central-difference scale, e.g. 0.05')
    p.add_argument('--source-transport',action='store_true',help='extra species/strain source probes; requires tangent-eps')
    p.add_argument('--instantaneous-transport',action='store_true',help='expensive Euler-step velocity transport; requires windows=steps, tangent-eps')
    p.add_argument('--partition',choices=['train','validation'],default='validation')
    p.add_argument('--path-id',action='append',help='exact path ID in selected cohort partition; repeat for a fixed panel')
    p.add_argument('--limit-paths',type=int,default=0,help='positive value marks a smoke run; prefix of selected partition')
    a=p.parse_args()
    if not 1<=a.windows<=a.steps or min(a.candidates,a.threads)<1 or a.limit_paths<0 or a.numerical_refinement not in (0,) and a.numerical_refinement<2:
        p.error('invalid audit budget')
    if (not math.isfinite(a.cap_factor) or a.cap_factor<0 or not 0<a.strain_limit<1
        or not all(math.isfinite(x) and x>0 for x in (a.ell,a.gamma,a.max_logstrain_norm,a.rmsd_tol,a.strain_tol))
        or (a.tangent_eps is not None and not 0<a.tangent_eps<=1)
        or (a.source_transport and a.tangent_eps is None)):
        p.error('invalid metric/solver/transport settings')
    if a.instantaneous_transport and (a.solver!='euler' or a.windows!=a.steps or a.tangent_eps is None):
        p.error('instantaneous transport requires Euler, --windows equal to --steps and --tangent-eps')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output directory is not empty')
    torch.set_num_threads(a.threads)
    ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
    provenance=ck.get('provenance',{})
    if (provenance.get('paths_sha256')!=digest(a.paths) or
        provenance.get('split_sha256')!=digest(a.split) or provenance.get('cohort')!=a.cohort):
        p.error('checkpoint and fixed split/data/cohort do not match')
    paths=load_paths(a.paths,a.device)
    train,val,_=cohort_paths(paths,a.split,a.cohort,a.paths)
    try:
        selected=select_audit_paths(train,val,a.partition,a.path_id,a.limit_paths)
    except ValueError as exc:
        p.error(str(exc))
    with torch.random.fork_rng(devices=[]):
        model=PolarFlow(**ck['config']).to(a.device).eval()
    model.load_state_dict(ck['model'])
    a.out.mkdir(parents=True,exist_ok=True)
    protocol=dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                  checkpoint_sha256=digest(a.checkpoint),paths_sha256=digest(a.paths),split_sha256=digest(a.split),
                  epoch=ck['epoch'],settings=ck['settings'],checkpoint_selection=ck.get('selection'),
                  model_config=ck['config'],torch_version=str(torch.__version__),
                  partition=a.partition,smoke=bool(a.limit_paths),
                  selected_path_ids=[meta['path_id'] for meta,_ in selected],
                  subset=bool(a.limit_paths or a.path_id),
                  times=[i/a.steps for i in range(a.steps+1)],
                  attribution_boundaries=[i*a.steps//a.windows for i in range(a.windows+1)],
                  notes='reference-only diagnostics; tangent probes approximate; observed contraction not global bound; finite coverage not nonpolar validity')
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding='utf-8')
    results=[]
    with (a.out/'draws.jsonl').open('w',encoding='utf-8') as f,(a.out/'contraction.jsonl').open('w',encoding='utf-8') as g:
        for meta,path in selected:
            r=audit_path(model,path,meta,ck['settings'],a,f,g)
            results.append(r)
            print(meta['path_id'],r['finite'],r['attempts'],r['mean'],flush=True)
    keys=sorted({k for r in results for k in r['mean']})
    macro_time=[]
    for j,t in enumerate(protocol['times'][:-1]):
        rows=[r['time_summary'][j] for r in results]
        macro_time.append(dict(t=t,**{mode:{c:{key:average([r[mode][c][key] for r in rows]) for key in ('error2','longitudinal2','transverse2','cosine','speed_ratio','projection_ratio','negative_projection','closure')} for c in ('joint','coordinate','strain')} for mode in ('teacher','on_policy')}))
    macro_windows=[]
    for j,(lo,hi) in enumerate(zip(protocol['attribution_boundaries'],protocol['attribution_boundaries'][1:])):
        rows=[r['window_summary'][j] for r in results]
        macro_windows.append(dict(start_step=lo,end_step=hi,**{key:average([r[key] for r in rows]) for key in ('mean_contribution_norm','mean_local_defect_norm','mean_signed_share','mean_tangent_relative_error')}))
    summary=dict(protocol=protocol,paths=results,macro_time=macro_time,macro_windows=macro_windows,attempts=sum(r['attempts'] for r in results),
                 generated=sum(r['generated'] for r in results),finite=sum(r['finite'] for r in results),numerical_attempts=sum(r['numerical_attempts'] for r in results),
                 numerical_converged=sum(r['numerical_converged'] for r in results),
                 macro={k:average([r['mean'].get(k) for r in results]) for k in keys})
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print('audit complete; generation/audit/attempts',summary['generated'],summary['finite'],summary['attempts'],summary['macro'],flush=True)


if __name__=='__main__':
    main()
