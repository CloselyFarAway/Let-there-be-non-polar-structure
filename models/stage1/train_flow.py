"""Train the trajectory flow from explicitly verified, aligned path records.

No MP downloads, guessed archive roles or automatic endpoint interpolation.
See docs/STAGE1_FLOW.md for the data contract.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random

import torch

from .flow import PolarFlow, Trajectory
from .generation_selection import evaluate_generation, guardrails, feasible, selection_key


def load_paths(path, device='cpu', dtype=torch.float32):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = data['trajectories']
    if not rows:
        raise ValueError('no trajectories')
    ids = set()
    result = []
    for r in rows:
        pid = r['path_id']
        if pid in ids:
            raise ValueError('duplicate path ID: '+pid)
        ids.add(pid)
        if not r['mpid'] or not r['formula'] or not r['frame_ids']:
            raise ValueError('missing path provenance: '+pid)
        if len(r['frame_ids']) != len(r['times']) or len(set(r['frame_ids'])) != len(r['times']):
            raise ValueError('frame IDs must identify each ordered frame: '+pid)
        if any(not isinstance(v,int) or isinstance(v,bool) for v in r['z']):
            raise ValueError('atomic numbers must be integers: '+pid)
        try:
            t = Trajectory(torch.tensor(r['z'], dtype=torch.long, device=device),
                           *[torch.tensor(r[k], dtype=dtype, device=device)
                             for k in ('frac','lattice','times')])
        except (ValueError, RuntimeError) as exc:
            raise ValueError(f'{pid}: {exc}') from exc
        result.append((r,t))
    return result


def split_paths(paths, seed=42, overfit=0):
    """Formula groups, with all paths of one polar ID kept together."""
    groups = {}
    formulas = {}
    for r,p in paths:
        if r['mpid'] in formulas and formulas[r['mpid']] != r['formula']:
            raise ValueError('inconsistent formula for '+r['mpid'])
        formulas[r['mpid']] = r['formula']
        groups.setdefault(r['formula'], []).append((r,p))
    keys = sorted(groups)
    if overfit:
        ids = sorted({r['mpid'] for r,_ in paths})[:overfit]
        return [x for x in paths if x[0]['mpid'] in ids], [], []
    random.Random(seed).shuffle(keys)
    if len(keys)<3:
        raise ValueError('Need >=3 formula groups; use --overfit for a smoke test')
    n=max(1,round(len(keys)*.1))
    return tuple([x for key in ks for x in groups[key]] for ks in (keys[2*n:],keys[:n],keys[n:2*n]))


def cohort_paths(paths, split_file, cohort, path_file):
    data=json.loads(Path(split_file).read_text(encoding='utf-8'))
    if hashlib.sha256(Path(path_file).read_bytes()).hexdigest()!=data['provenance']['paths_sha256']:
        raise ValueError('fixed split does not match trajectory file')
    chosen=data['cohorts'][cohort]
    by_id={r['path_id']:(r,t) for r,t in paths}
    all_sets=[set(data[k]) for k in ('train','validation','test')]
    if set.union(*all_sets)!=set(by_id) or sum(map(len,all_sets))!=len(by_id):
        raise ValueError('invalid fixed split partition')
    if not set(chosen['train'])<=all_sets[0] or set(chosen['validation'])!=all_sets[1] or set(chosen['test'])!=all_sets[2]:
        raise ValueError('cohort changes held-out split')
    out=tuple([by_id[i] for i in chosen[k]] for k in ('train','validation','test'))
    if any(not v for v in out):
        raise ValueError('empty cohort split')
    cap=chosen['cutoff_angstrom']
    if cap is not None:
        for r,t in out[0]:
            # Recheck in float64 using the data preparation metric.
            from data_pipeline.distortion_database import metrics
            if metrics(r)['endpoint_dmax']>=cap:
                raise ValueError('out-of-cohort training path: '+r['path_id'])
    return out


def sample_times(rng, n=1, mode='uniform'):
    """Equal-width strata estimate the same uniform-time objective."""
    if n < 1 or mode not in ('uniform', 'stratified'):
        raise ValueError('invalid time sampling')
    if mode == 'uniform':
        return [rng.random() for _ in range(n)]
    return [(j + rng.random()) / n for j in range(n)]


def train_epoch(model, paths, settings, rng, generator, optimizer=None,
                time_samples=1, time_sampling='uniform', limit=None, seen=None):
    """One pass over paths; `limit` truncates a training epoch after the full
    shuffle (final partial epoch of an exact update budget) and `seen`
    collects the path IDs actually used."""
    model.train(optimizer is not None)
    order = list(paths)
    if optimizer is not None:
        rng.shuffle(order)
    if limit is not None:
        if optimizer is None or not 1 <= limit <= len(order):
            raise ValueError('invalid update limit')
        order = order[:limit]
    totals = dict(loss=0., coordinate=0., strain=0., magnitude=0.)
    # One update per path; average local losses at unchanged parameters.
    with torch.set_grad_enabled(optimizer is not None):
        for r,path in order:
            if seen is not None:
                seen.append(r['path_id'])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            for t in sample_times(rng, time_samples, time_sampling):
                loss, parts = model.loss(path, t, generator=generator, **settings)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite loss on '+r['path_id'])
                if optimizer is not None:
                    (loss if time_samples == 1 else loss/time_samples).backward()
                totals['loss'] += float(loss.detach())/time_samples
                for k,v in parts.items():
                    totals[k] = totals.get(k,0.) + float(v.detach())/time_samples
            if optimizer is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
    return {k:v/len(order) for k,v in totals.items()} if order else {}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, help='Default 100; not with --max-updates')
    p.add_argument('--time-sampling', choices=['uniform','stratified'], default='uniform')
    p.add_argument('--time-samples', type=int, default=1, help='Local time/noise samples per training path update')
    p.add_argument('--split',type=Path,help='Fixed full-population split JSON')
    p.add_argument('--cohort',choices=['dmax_010','dmax_030','smooth_all'])
    p.add_argument('--overfit', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--frequencies', type=int, default=16)
    p.add_argument('--noise-scale', type=float, default=.25)
    p.add_argument('--floor', type=float, default=.01)
    p.add_argument('--sigma-min',type=float,default=0.)
    p.add_argument('--path-kind',choices=['archive','linear'],default='archive')
    p.add_argument('--prior-kind',choices=['species','uniform'],default='species')
    p.add_argument('--lattice-weight', type=float, default=1.)
    p.add_argument('--magnitude-weight', type=float, default=1.)
    p.add_argument('--reconstruction-weight',type=float,default=0.)
    p.add_argument('--endpoint-strain-weight',type=float,default=0.)
    p.add_argument('--direction-weight',type=float,default=0.)
    p.add_argument('--rollout-steps',type=int,default=8)
    p.add_argument('--rollout-cap-factor',type=float,default=5.)
    p.add_argument('--rollout-strain-limit',type=float,default=.30)
    p.add_argument('--generation-every',type=int,default=0,help='0 disables generation-aware checkpoint selection')
    p.add_argument('--generation-baseline',type=Path,help='Existing fixed-split baseline checkpoint for validation guardrails')
    p.add_argument('--generation-candidates',type=int,default=10)
    p.add_argument('--generation-steps',type=int,default=64)
    p.add_argument('--generation-seed',type=int,default=42)
    p.add_argument('--generation-cap-factor',type=float,default=5.)
    p.add_argument('--generation-strain-limit',type=float,default=.30)
    p.add_argument('--generation-rmsd-factor',type=float,default=1.1)
    p.add_argument('--generation-strain-factor',type=float,default=1.1)
    p.add_argument('--fold-manifest',type=Path,help='Opt-in fixed-budget mode: canonical grouped-fold membership JSON')
    p.add_argument('--fold',choices=['fold_1','fold_2','fold_3'],help='Held-out outer fold (fixed-budget mode)')
    p.add_argument('--fold-model',choices=['A','B','C','D'],help='Distortion cohort (fixed-budget mode)')
    p.add_argument('--max-updates',type=int,help='Fixed-budget mode: stop after exactly this many optimizer updates '
                                                    '(final partial epoch allowed); replaces --epochs')
    p.add_argument('--expansion-membership',type=Path,help='Fixed-budget mode: frozen training-only expansion membership JSON')
    p.add_argument('--expansion-paths',type=Path,help='Trajectory file of the expansion membership')
    a=p.parse_args()
    if a.max_updates is not None and a.epochs is not None:
        p.error('--max-updates replaces --epochs')
    if a.max_updates is None and a.epochs is None:
        a.epochs=100
    if a.fold_manifest or a.fold or a.fold_model:
        if not (a.fold_manifest and a.fold and a.fold_model):
            p.error('--fold-manifest, --fold and --fold-model must be supplied together')
        if a.split or a.cohort or a.overfit or a.generation_every or a.generation_baseline:
            p.error('fixed-budget mode excludes --split/--cohort/--overfit and generation selection')
        return train_fixed_budget(a,p)
    if a.max_updates is not None or a.expansion_membership or a.expansion_paths:
        p.error('--max-updates and expansion membership require fixed-budget mode')
    if not math.isfinite(a.sigma_min) or not 0<=a.sigma_min<1:
        p.error('--sigma-min must be in [0,1)')
    if a.sigma_min and (a.reconstruction_weight or a.endpoint_strain_weight or a.direction_weight):
        p.error('positive terminal noise is a V1-only controlled experiment')
    if a.generation_every<0 or min(a.generation_candidates,a.generation_steps)<1 or not (
            math.isfinite(a.generation_cap_factor) and a.generation_cap_factor>=0
            and 0<a.generation_strain_limit<1
            and all(math.isfinite(v) and v>=1 for v in (a.generation_rmsd_factor,a.generation_strain_factor))):
        p.error('invalid generation selection settings')
    if a.generation_every and (not a.generation_baseline or not a.split or not a.cohort or a.overfit):
        p.error('generation selection requires --generation-baseline and a fixed split/cohort')
    if a.generation_baseline and not a.generation_every:
        p.error('--generation-baseline requires --generation-every')
    if a.rollout_steps<1 or not 0<a.rollout_strain_limit<1 or any(
            not math.isfinite(v) or v<0 for v in (a.reconstruction_weight,
            a.endpoint_strain_weight,a.direction_weight,a.rollout_cap_factor)):
        p.error('invalid endpoint objective settings')
    if min(a.epochs,a.threads,a.hidden,a.layers,a.frequencies,a.time_samples)<1 or a.overfit<0:
        p.error('invalid count')
    if any(not math.isfinite(v) or v<0 for v in
           (a.noise_scale,a.floor,a.lattice_weight,a.magnitude_weight)) or not math.isfinite(a.lr) or a.lr<=0:
        p.error('invalid training settings')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output already exists')
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    paths=load_paths(a.paths,a.device)
    if bool(a.split)!=bool(a.cohort) or (a.split and a.overfit):
        p.error('--split and --cohort must be supplied together; incompatible with --overfit')
    train,val,test=(cohort_paths(paths,a.split,a.cohort,a.paths) if a.split else split_paths(paths,a.seed,a.overfit))
    config=dict(hidden=a.hidden,layers=a.layers,frequencies=a.frequencies)
    settings=dict(noise_scale=a.noise_scale,floor=a.floor,lattice_weight=a.lattice_weight,
                  magnitude_weight=a.magnitude_weight)
    if a.sigma_min:
        settings['sigma_min']=a.sigma_min
    if a.path_kind!='archive':
        settings['path_kind']=a.path_kind
    if a.prior_kind!='species':
        settings['prior_kind']=a.prior_kind
    augmented=bool(a.reconstruction_weight or a.endpoint_strain_weight or a.direction_weight)
    if augmented:
        settings.update(reconstruction_weight=a.reconstruction_weight,
                        endpoint_strain_weight=a.endpoint_strain_weight,
                        direction_weight=a.direction_weight,rollout_steps=a.rollout_steps,
                        rollout_cap_factor=a.rollout_cap_factor,rollout_strain_limit=a.rollout_strain_limit)
    selection_config=None
    baseline_report=None
    limits=None
    if a.generation_every:
        ck=torch.load(a.generation_baseline,map_location=a.device,weights_only=True)
        bp=ck.get('provenance',{})
        if (bp.get('paths_sha256')!=hashlib.sha256(a.paths.read_bytes()).hexdigest()
            or bp.get('split_sha256')!=hashlib.sha256(a.split.read_bytes()).hexdigest()
            or bp.get('cohort')!=a.cohort or ck['config']!=config
            or any(ck['settings'].get(k)!=settings[k] for k in ('noise_scale','floor'))):
            p.error('generation baseline must match cohort, data, split, architecture and noise settings')
        generation_kwargs=dict(candidates=a.generation_candidates,steps=a.generation_steps,
                               seed=a.generation_seed,cap_factor=a.generation_cap_factor,
                               strain_limit=a.generation_strain_limit,reference_floor=.01,prediction_floor=1e-8)
        # Constructing the baseline model must not change training initialization.
        with torch.random.fork_rng(devices=[]):
            baseline=PolarFlow(**ck['config']).to(a.device)
        baseline.load_state_dict(ck['model'])
        baseline_report=evaluate_generation(baseline,val,ck['settings'],**generation_kwargs)
        limits=guardrails(baseline_report['summary'],a.generation_rmsd_factor,a.generation_strain_factor)
        selection_config=dict(**generation_kwargs,every=a.generation_every,
                              baseline_sha256=hashlib.sha256(a.generation_baseline.read_bytes()).hexdigest(),
                              baseline_epoch=ck['epoch'],rmsd_factor=a.generation_rmsd_factor,
                              strain_factor=a.generation_strain_factor,guardrails=limits)
        del baseline,ck
        print('generation baseline',baseline_report['summary'],'guardrails',limits,flush=True)
    model=PolarFlow(**config).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr)
    rng=random.Random(a.seed)
    generator=torch.Generator(device=a.device).manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'split.json').write_text(json.dumps({k:[r['path_id'] for r,_ in v]
                              for k,v in [('train',train),('validation',val),('test',test)]},indent=2))
    provenance=dict(paths_sha256=hashlib.sha256(a.paths.read_bytes()).hexdigest(),
                    split_sha256=hashlib.sha256(a.split.read_bytes()).hexdigest() if a.split else None,
                    cohort=a.cohort,seed=a.seed,epochs=a.epochs,lr=a.lr,
                    time_sampling=a.time_sampling,time_samples=a.time_samples,
                    evaluation_time_sampling='uniform',evaluation_time_samples=1,
                    train_paths=len(train),validation_paths=len(val),test_paths=len(test))
    (a.out/'run_config.json').write_text(json.dumps(dict(provenance=provenance,model=config,settings=settings,
                                                        generation_selection=selection_config),indent=2))
    best=float('inf')
    best_aux={}
    best_generation=None
    best_unconstrained=None
    generation_history=[]
    def evaluate(rows):
        eval_settings=dict(settings)
        if selection_config:
            # V1 gets the same auxiliary diagnostics without changing its objective.
            eval_settings.update(endpoint_diagnostics=True,rollout_steps=a.rollout_steps,
                                 rollout_cap_factor=a.rollout_cap_factor,rollout_strain_limit=a.rollout_strain_limit)
        return train_epoch(model,rows,eval_settings,random.Random(a.seed+1),
                           torch.Generator(device=a.device).manual_seed(a.seed+1))
    def save_checkpoint(filename, epoch, criterion, score, generation=None):
        record=dict(model=model.state_dict(),config=config,settings=settings,
                    epoch=epoch,provenance=provenance,
                    selection=dict(criterion=criterion,score=score,protocol=selection_config))
        if generation is not None:
            record['generation_validation']=generation
        torch.save(record,a.out/filename)
    if selection_config:
        (a.out/'generation_baseline.json').write_text(json.dumps(baseline_report,indent=2,allow_nan=False))
        (a.out/'generation_checkpoints').mkdir()
    with (a.out/'history.csv').open('w',newline='') as f:
        keys=['loss','coordinate','strain','magnitude']
        if augmented or selection_config:
            keys+=['reconstruction','endpoint_strain','direction']
        writer=csv.DictWriter(f,fieldnames=['epoch']+[s+'_'+k for s in ('train','val') for k in keys])
        writer.writeheader()
        for epoch in range(1,a.epochs+1):
            tr=train_epoch(model,train,settings,rng,generator,optimizer,
                           time_samples=a.time_samples,time_sampling=a.time_sampling)
            va=evaluate(val)
            row=dict(epoch=epoch,**{'train_'+k:v for k,v in tr.items()},
                     **{'val_'+k:v for k,v in va.items()})
            writer.writerow(row);f.flush()
            print(row,flush=True)
            score=(va or tr)['loss']
            if score<best:
                best=score
                save_checkpoint('best.pt',epoch,'total',score)
                save_checkpoint('best_total.pt',epoch,'total',score)
            for key in ('direction','reconstruction'):
                if key in va and va[key]<best_aux.get(key,float('inf')):
                    best_aux[key]=va[key]
                    save_checkpoint('best_'+key+'.pt',epoch,key,va[key])
            if selection_config and (epoch%a.generation_every==0 or epoch==a.epochs):
                report=evaluate_generation(model,val,settings,**generation_kwargs)
                s=report['summary']
                allowed=feasible(s,limits)
                record=dict(epoch=epoch,feasible=allowed,**report)
                with (a.out/'generation_history.jsonl').open('a',encoding='utf-8') as g:
                    g.write(json.dumps(record,allow_nan=False)+'\n')
                generation_history.append(dict(epoch=epoch,feasible=allowed,**s))
                key=selection_key(s,epoch)
                save_checkpoint(f'generation_checkpoints/epoch_{epoch:04d}.pt',epoch,'generation_snapshot',
                                s['direction_score'],record)
                if best_unconstrained is None or key>best_unconstrained[0]:
                    best_unconstrained=(key,epoch)
                    save_checkpoint('best_generation_unconstrained.pt',epoch,'generation_unconstrained',
                                    s['direction_score'],record)
                if allowed and (best_generation is None or key>best_generation[0]):
                    best_generation=(key,epoch)
                    save_checkpoint('best_generation.pt',epoch,'generation_feasible',s['direction_score'],record)
                print('generation validation',epoch,s,'feasible',allowed,flush=True)
    save_checkpoint('last.pt',a.epochs,'last',None)
    if selection_config:
        result=dict(protocol=selection_config,baseline=baseline_report['summary'],
                    selected_epoch=best_generation[1] if best_generation else None,
                    unconstrained_epoch=best_unconstrained[1] if best_unconstrained else None,
                    status='selected' if best_generation else 'no_feasible_checkpoint',
                    evaluations=generation_history)
        (a.out/'generation_selection.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print('generation selection',result['status'],result['selected_epoch'],flush=True)
    saved=torch.load(a.out/'best.pt',map_location=a.device,weights_only=True)
    model.load_state_dict(saved['model'])
    metrics=dict(best_epoch=saved['epoch'], train=evaluate(train), validation=evaluate(val),
                 test=evaluate(test), note='training objective, not generation success; augmented totals differ from baseline' if augmented else 'vector-field loss, not generation success')
    if selection_config:
        metrics['generation_selected_epoch']=best_generation[1] if best_generation else None
        metrics['note']+='; train/validation/test objective metrics refer to best.pt (total), not best_generation.pt'
    (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2))


def train_fixed_budget(a, p):
    """Grouped-fold fixed budget: no outer, validation or test evaluation.

    Trains on the manifest's exact cohort membership for a.epochs, logs the
    training objective only and saves last.pt. No best/auxiliary/generation
    checkpoint, no early stopping, no reload. The outer fold is only loaded to
    verify it is disjoint from training; it is never passed to the model.

    Opt-in extensions (Stage 1 Extension); without them every output file is
    unchanged: --path-kind linear (endpoint-linear conditional path),
    --max-updates (exact optimizer-update budget, final partial epoch allowed)
    and a frozen training-only expansion membership added to cohort D.
    """
    import time
    from .grouped_folds import fold_cohort
    if (a.time_samples!=1 or a.time_sampling!='uniform' or a.sigma_min
            or a.prior_kind!='species' or a.reconstruction_weight or a.endpoint_strain_weight or a.direction_weight):
        p.error('fixed-budget mode is restricted to the V1 Uniform-1 objective')
    if bool(a.expansion_membership)!=bool(a.expansion_paths):
        p.error('--expansion-membership and --expansion-paths must be supplied together')
    if a.expansion_membership and a.fold_model!='D':
        p.error('expansion membership extends the full cohort D only')
    extended=a.max_updates is not None or a.expansion_membership is not None
    if min(a.max_updates if a.epochs is None else a.epochs,a.threads,a.hidden,a.layers,a.frequencies)<1:
        p.error('invalid count')
    if any(not math.isfinite(v) or v<0 for v in
           (a.noise_scale,a.floor,a.lattice_weight,a.magnitude_weight)) or not math.isfinite(a.lr) or a.lr<=0:
        p.error('invalid training settings')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output already exists')
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    paths=load_paths(a.paths,a.device)
    try:
        train,outer=fold_cohort(a.fold_manifest,a.fold,a.fold_model,paths,a.paths)
        extra=[]
        if a.expansion_membership:
            from .training_expansion import expansion_cohort
            extra=expansion_cohort(a.expansion_membership,a.fold,a.path_kind,a.fold_manifest,a.paths,paths,
                                   a.expansion_paths,load_paths(a.expansion_paths,a.device))
    except ValueError as exc:
        p.error(str(exc))
    del outer
    base_train=len(train)
    train=train+extra
    config=dict(hidden=a.hidden,layers=a.layers,frequencies=a.frequencies)
    settings=dict(noise_scale=a.noise_scale,floor=a.floor,lattice_weight=a.lattice_weight,
                  magnitude_weight=a.magnitude_weight)
    if a.path_kind!='archive':
        settings['path_kind']=a.path_kind
    # Nothing above draws from the torch RNG: initial parameters depend on the seed only.
    model=PolarFlow(**config).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr)
    rng=random.Random(a.seed)
    generator=torch.Generator(device=a.device).manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(a.fold_manifest.read_text(encoding='utf-8'))
    split=dict(train=[r['path_id'] for r,_ in train[:base_train]],
               outer_evaluation_not_used_in_training=manifest['folds'][a.fold]['outer_evaluation'],
               historical_test_not_used=manifest['historical_test'])
    if extra:
        split['train_expansion']=[r['path_id'] for r,_ in extra]
    (a.out/'split.json').write_text(json.dumps(split,indent=2))
    budget=a.max_updates if a.max_updates is not None else a.epochs*len(train)
    epochs=a.epochs if a.max_updates is None else math.ceil(budget/len(train))
    provenance=dict(paths_sha256=hashlib.sha256(a.paths.read_bytes()).hexdigest(),split_sha256=None,
                    fold_manifest_sha256=hashlib.sha256(a.fold_manifest.read_bytes()).hexdigest(),
                    fold=a.fold,fold_model=a.fold_model,cohort=f'{a.fold}/{a.fold_model}',
                    mode='fixed_budget',seed=a.seed,epochs=epochs,lr=a.lr,
                    time_sampling=a.time_sampling,time_samples=a.time_samples,
                    train_paths=len(train),validation_paths=0,test_paths=0)
    if extended:
        provenance.update(max_updates=a.max_updates,path_kind=a.path_kind,base_train_paths=base_train,
                          expansion_train_paths=len(extra),
                          initial_parameters_sha256=state_digest(model))
        if extra:
            provenance.update(expansion_membership_sha256=hashlib.sha256(a.expansion_membership.read_bytes()).hexdigest(),
                              expansion_paths_sha256=hashlib.sha256(a.expansion_paths.read_bytes()).hexdigest())
    (a.out/'run_config.json').write_text(json.dumps(dict(provenance=provenance,model=config,settings=settings,
                                                        generation_selection=None,
                                                        optimizer=dict(name='AdamW',lr=a.lr,grad_clip_norm=1.)),indent=2))
    updates=0
    seen=[] if extended else None
    start=time.time()
    with (a.out/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch']+['train_'+k for k in ('loss','coordinate','strain','magnitude')]
                              +['optimizer_updates','wall_seconds']+(['epoch_updates'] if extended else []))
        writer.writeheader()
        for epoch in range(1,epochs+1):
            step=min(len(train),budget-updates)
            tr=train_epoch(model,train,settings,rng,generator,optimizer,
                           time_samples=a.time_samples,time_sampling=a.time_sampling,
                           limit=step if step<len(train) else None,seen=seen)
            updates+=step
            row=dict(epoch=epoch,**{'train_'+k:v for k,v in tr.items()},
                     optimizer_updates=updates,wall_seconds=round(time.time()-start,3))
            if extended:
                row['epoch_updates']=step
            writer.writerow(row);f.flush()
            print(row,flush=True)
    if updates!=budget:
        raise RuntimeError('optimizer update budget not met')
    torch.save(dict(model=model.state_dict(),config=config,settings=settings,epoch=epochs,
                    provenance=provenance,selection=dict(criterion='fixed_budget_last',score=None,protocol=None)),
               a.out/'last.pt')
    summary=dict(epochs=epochs,train_paths=len(train),optimizer_updates=updates,
                 wall_seconds=time.time()-start,threads=a.threads,checkpoint='last.pt',
                 evaluated=dict(outer_fold=False,validation=False,historical_test=False),
                 note='fixed budget; training objective only; no checkpoint selection')
    if extended:
        summary.update(final_epoch_updates=step,complete_epochs=updates//len(train),
                       note=summary['note']+'; equal update budgets do not imply equal convergence')
        exposure={}
        for pid in seen:
            exposure[pid]=exposure.get(pid,0)+1
        expansion_ids={r['path_id'] for r,_ in extra}
        (a.out/'exposure.json').write_text(json.dumps(dict(
            updates_by_source=dict(base=sum(v for k,v in exposure.items() if k not in expansion_ids),
                                   expansion=sum(v for k,v in exposure.items() if k in expansion_ids)),
            updates_per_path=dict(sorted(exposure.items())),
            paths_never_used=sorted({r['path_id'] for r,_ in train}-set(exposure))),indent=2))
    (a.out/'training_summary.json').write_text(json.dumps(summary,indent=2))


def state_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__=='__main__':
    main()
