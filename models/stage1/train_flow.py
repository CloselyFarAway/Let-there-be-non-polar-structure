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


def load_paths(path, device='cpu'):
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
                           *[torch.tensor(r[k], dtype=torch.float32, device=device)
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


def train_epoch(model, paths, settings, rng, generator, optimizer=None):
    model.train(optimizer is not None)
    order = list(paths)
    if optimizer is not None:
        rng.shuffle(order)
    totals = dict(loss=0., coordinate=0., strain=0., magnitude=0.)
    # Every path is seen once per epoch, at a random continuous path position.
    with torch.set_grad_enabled(optimizer is not None):
        for r,path in order:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            loss, parts = model.loss(path, rng.random(), generator=generator, **settings)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss on '+r['path_id'])
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
            totals['loss'] += float(loss.detach())
            for k,v in parts.items():
                totals[k] = totals.get(k,0.) + float(v.detach())
    return {k:v/len(order) for k,v in totals.items()} if order else {}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=100)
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
    p.add_argument('--lattice-weight', type=float, default=1.)
    p.add_argument('--magnitude-weight', type=float, default=1.)
    p.add_argument('--reconstruction-weight',type=float,default=0.)
    p.add_argument('--endpoint-strain-weight',type=float,default=0.)
    p.add_argument('--direction-weight',type=float,default=0.)
    p.add_argument('--rollout-steps',type=int,default=8)
    p.add_argument('--rollout-cap-factor',type=float,default=5.)
    p.add_argument('--rollout-strain-limit',type=float,default=.30)
    a=p.parse_args()
    if a.rollout_steps<1 or not 0<a.rollout_strain_limit<1 or any(
            not math.isfinite(v) or v<0 for v in (a.reconstruction_weight,
            a.endpoint_strain_weight,a.direction_weight,a.rollout_cap_factor)):
        p.error('invalid endpoint objective settings')
    if min(a.epochs,a.threads,a.hidden,a.layers,a.frequencies)<1 or a.overfit<0:
        p.error('invalid count')
    if any(not math.isfinite(v) or v<0 for v in
           (a.noise_scale,a.floor,a.lattice_weight,a.magnitude_weight)) or not math.isfinite(a.lr) or a.lr<=0:
        p.error('invalid training settings')
    if (a.out/'history.csv').exists():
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
    augmented=bool(a.reconstruction_weight or a.endpoint_strain_weight or a.direction_weight)
    if augmented:
        settings.update(reconstruction_weight=a.reconstruction_weight,
                        endpoint_strain_weight=a.endpoint_strain_weight,
                        direction_weight=a.direction_weight,rollout_steps=a.rollout_steps,
                        rollout_cap_factor=a.rollout_cap_factor,rollout_strain_limit=a.rollout_strain_limit)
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
                    train_paths=len(train),validation_paths=len(val),test_paths=len(test))
    (a.out/'run_config.json').write_text(json.dumps(dict(provenance=provenance,model=config,settings=settings),indent=2))
    best=float('inf')
    def evaluate(rows):
        return train_epoch(model,rows,settings,random.Random(a.seed+1),
                           torch.Generator(device=a.device).manual_seed(a.seed+1))
    with (a.out/'history.csv').open('w',newline='') as f:
        keys=['loss','coordinate','strain','magnitude']
        if augmented:
            keys+=['reconstruction','endpoint_strain','direction']
        writer=csv.DictWriter(f,fieldnames=['epoch']+[s+'_'+k for s in ('train','val') for k in keys])
        writer.writeheader()
        for epoch in range(1,a.epochs+1):
            tr=train_epoch(model,train,settings,rng,generator,optimizer)
            va=evaluate(val)
            row=dict(epoch=epoch,**{'train_'+k:v for k,v in tr.items()},
                     **{'val_'+k:v for k,v in va.items()})
            writer.writerow(row);f.flush()
            print(row,flush=True)
            score=(va or tr)['loss']
            if score<best:
                best=score
                torch.save(dict(model=model.state_dict(),config=config,settings=settings,
                                epoch=epoch,provenance=provenance),a.out/'best.pt')
    saved=torch.load(a.out/'best.pt',map_location=a.device,weights_only=True)
    model.load_state_dict(saved['model'])
    metrics=dict(best_epoch=saved['epoch'], train=evaluate(train), validation=evaluate(val),
                 test=evaluate(test), note='training objective, not generation success; augmented totals differ from baseline' if augmented else 'vector-field loss, not generation success')
    (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2))


if __name__=='__main__':
    main()
