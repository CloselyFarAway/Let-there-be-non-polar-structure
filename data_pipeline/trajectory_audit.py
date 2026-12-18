"""Read-only target-velocity and existing split audit; no neural field fit."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import torch

from models.stage1.deformation_metric import DeformationMetric, sub
from models.stage1.flow import conditional_state, noise_draw
from models.stage1.train_flow import load_paths


def distortion_band(dmax):
    return 'low' if dmax < .1 else 'medium' if dmax < .3 else 'high'


@torch.no_grad()
def target_consistency(path, xi, path_kind='archive'):
    """sigma_min=0, fixed xi; midpoint rule is exact on each affine segment."""
    metric = DeformationMetric(path.lattice)
    start = (xi, torch.zeros_like(path.strains[0]))
    end = (path.offsets[-1], path.strains[-1])
    state = start
    errors = {}

    def record(key, a, b):
        raw = metric.raw(sub(a, b))
        entry = errors.setdefault(key, {k: 0. for k in raw})
        for k, value in raw.items():
            if not math.isfinite(value):
                raise ValueError('nonfinite target consistency error')
            entry[k] = max(entry[k], value)

    record('initial', conditional_state(path, 0., xi, path_kind=path_kind)[0], start)
    record('terminal', conditional_state(path, 1., xi, path_kind=path_kind)[0], end)
    for a, b in zip(path.times[:-1], path.times[1:]):
        h = b - a
        t = (a + b) / 2
        _, velocity = conditional_state(path, t, xi, path_kind=path_kind)
        left = conditional_state(path, t-h/4, xi, path_kind=path_kind)[0]
        right = conditional_state(path, t+h/4, xi, path_kind=path_kind)[0]
        secant = tuple((y-x)/(h/2) for x,y in zip(left,right))
        record('derivative', velocity, secant)
        state = tuple(x+h*v for x,v in zip(state,velocity))
        record('knot', state, conditional_state(path,b,xi,path_kind=path_kind)[0])
    record('integrated_endpoint', state, end)
    return errors


def split_membership(split, paths_sha256, ids):
    if split['provenance']['paths_sha256'] != paths_sha256:
        raise ValueError('split does not match trajectory file')
    roles = {}
    for role in ('train','validation','test'):
        for pid in split[role]:
            if pid in roles:
                raise ValueError('duplicate split path: '+pid)
            roles[pid] = role
    if set(roles) != set(ids):
        raise ValueError('split does not partition the trajectory file')
    return roles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths', type=Path, required=True)
    p.add_argument('--split', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='New JSON output file')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--tol', type=float, default=1e-9)
    a = p.parse_args()
    if a.out.exists() or not math.isfinite(a.tol) or a.tol <= 0:
        p.error('output must be new; tolerance must be positive and finite')
    paths = load_paths(a.paths, dtype=torch.float64)
    paths_sha = hashlib.sha256(a.paths.read_bytes()).hexdigest()
    split = json.loads(a.split.read_text(encoding='utf-8'))
    roles = split_membership(split, paths_sha, [r['path_id'] for r,_ in paths])
    generator = torch.Generator().manual_seed(a.seed)
    rows = []
    counts = {role: Counter({'low':0,'medium':0,'high':0})
              for role in ('train','validation','test')}
    for r,path in paths:
        # Diagnostic-only, independent of model/learned prior.
        xi = noise_draw(path.z,path.lattice,path.lattice.new_full((len(path.z),),.1),
                        noise_scale=1.,floor=0.,generator=generator)
        disp = (path.offsets[-1]@path.lattice).norm(dim=-1)
        dmax = float(disp.max())
        role = roles[r['path_id']]
        band = distortion_band(dmax)
        counts[role][band] += 1
        errors = target_consistency(path,xi)
        passed = all(value <= a.tol for check in errors.values() for value in check.values())
        rows.append(dict(path_id=r['path_id'],mpid=r['mpid'],formula=r['formula'],
                         partition=role,band=band,endpoint_dmax=dmax,
                         endpoint_rms=float(disp.square().mean().sqrt()),
                         errors=errors,passed=passed))
    summary = dict(paths_sha256=paths_sha,split_sha256=hashlib.sha256(a.split.read_bytes()).hexdigest(),
                   tolerance=a.tol,seed=a.seed,dtype='float64',sigma_min=0.,
                   noise_scale_angstrom=.1,counts=counts,n_paths=len(rows),
                   passed=sum(r['passed'] for r in rows),paths=rows)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='paths'},indent=2))
    if summary['passed'] != len(rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
