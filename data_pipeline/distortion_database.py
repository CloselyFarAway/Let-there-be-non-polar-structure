"""Compute distortion in the exact centered polar-reference metric of PolarFlow."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from .audit_source_overlap import canonical_formula, alias_index, aliases

CUTOFFS = {'dmax_010': .1, 'dmax_030': .3, 'smooth_all': None}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(record):
    z = np.asarray(record['z'])
    frac = np.asarray(record['frac'], dtype=float)
    lattice = np.asarray(record['lattice'], dtype=float)
    if frac.ndim != 3 or frac.shape[1:] != (len(z),3) or lattice.shape != (len(frac),3,3):
        raise ValueError('invalid path arrays')
    x = frac-frac[0]
    x -= x.mean(axis=1,keepdims=True)
    d = np.linalg.norm(x@lattice[0],axis=-1)
    c = np.linalg.cholesky(lattice[0]@lattice[0].T)
    strain = []
    for l in lattice:
        a = np.linalg.solve(c,l)
        vals,vecs = np.linalg.eigh(a@a.T)
        if np.any(vals<=0):
            raise ValueError('nonpositive lattice metric')
        strain.append((vecs*(.5*np.log(vals)))@vecs.T)
    strain = np.asarray(strain)
    if not np.isfinite(d).all() or not np.isfinite(strain).all():
        raise ValueError('nonfinite distortion')
    return dict(path_id=record['path_id'],mpid=record['mpid'],formula=record['formula'],
                endpoint_dmax=float(d[-1].max()),endpoint_rms=float(np.sqrt(np.mean(d[-1]**2))),
                path_dmax=float(d.max()),endpoint_strain_norm=float(np.linalg.norm(strain[-1])),
                path_strain_norm=float(np.linalg.norm(strain,axis=(1,2)).max()),
                volume_ratio=float(abs(np.linalg.det(lattice[-1])/np.linalg.det(lattice[0]))),
                species={str(int(e)):dict(endpoint_rms=float(np.sqrt(np.mean(d[-1,z==e]**2))),
                    endpoint_max=float(d[-1,z==e].max()),path_max=float(d[:,z==e].max()))
                    for e in sorted(set(z))},source_metadata=record.get('source_metadata',{}))


def fixed_split(rows, manifest, seed=42):
    """Join composition groups and all known alias-connected polar IDs.

    Stratify groups by smallest available endpoint displacement so the small
    cohort has a chance of training representation. Split before filtering.
    """
    lookup,_ = alias_index(manifest)
    parent = list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen={}
    for i,r in enumerate(rows):
        keys=[('formula',canonical_formula(r['formula']))]
        keys += [('id',v) for v in aliases(r['mpid'],lookup)]
        for key in keys:
            if key in seen:
                parent[root(i)]=root(seen[key])
            else:
                seen[key]=i
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault(root(i),[]).append(r)
    if len(groups)<3:
        raise ValueError('need at least three independent groups')
    buckets={k:[] for k in CUTOFFS}
    for g in groups.values():
        d=min(r['endpoint_dmax'] for r in g)
        k='dmax_010' if d<.1 else 'dmax_030' if d<.3 else 'smooth_all'
        buckets[k].append(g)
    split={k:[] for k in ('train','validation','test')}
    rng=random.Random(seed)
    for bucket in buckets.values():
        bucket.sort(key=lambda g:sorted(r['path_id'] for r in g))
        rng.shuffle(bucket)
        n=max(1,round(.1*len(bucket))) if len(bucket)>=3 else 0
        for role,gs in [('validation',bucket[:n]),('test',bucket[n:2*n]),('train',bucket[2*n:])]:
            split[role].extend(r['path_id'] for g in gs for r in g)
    # If all bins were too small, fail instead of silently changing the policy.
    if any(not v for v in split.values()):
        raise ValueError('empty fixed split; review group counts')
    return {k:sorted(v) for k,v in split.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paths',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('data/raw/manifest.json'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output directory is not empty')
    data=json.loads(a.paths.read_text(encoding='utf-8'))
    rows=[metrics(r) for r in data['trajectories']]
    if not rows or len({r['path_id'] for r in rows})!=len(rows):
        raise ValueError('empty or duplicate paths')
    manifest=json.loads(a.manifest.read_text(encoding='utf-8'))
    split=fixed_split(rows,manifest,a.seed)
    by_id={r['path_id']:r for r in rows}
    cohorts={}
    for name,cap in CUTOFFS.items():
        ids=[i for i in split['train'] if cap is None or by_id[i]['endpoint_dmax']<cap]
        if not ids:
            raise ValueError('empty training cohort: '+name)
        cohorts[name]=dict(cutoff_angstrom=cap,train=ids,validation=split['validation'],test=split['test'])
    provenance=dict(paths_sha256=digest(a.paths),manifest_sha256=digest(a.manifest),seed=a.seed,
                    cutoff_metric='centered_internal_endpoint_max_angstrom',
                    split_policy='composition+known_alias_groups; stratified by group min endpoint dmax')
    a.out.mkdir(parents=True,exist_ok=True)
    for name,obj in [('distortion_database.json',dict(provenance=provenance,paths=rows)),
                     ('splits.json',dict(provenance=provenance,**split,cohorts=cohorts))]:
        (a.out/name).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    fields=['path_id','mpid','formula','endpoint_dmax','endpoint_rms','path_dmax',
            'endpoint_strain_norm','path_strain_norm','volume_ratio']
    with (a.out/'distortion_database.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:{s:len(v[s]) for s in ('train','validation','test')} for k,v in cohorts.items()},indent=2))


if __name__=='__main__':
    main()
