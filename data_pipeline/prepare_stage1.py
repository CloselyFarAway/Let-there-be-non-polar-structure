"""Prepare only curated Smidt MP endpoint pairs; no network requests."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from models.stage1.validation import POLAR, DEFAULT_SYMPREC, symmetry_info


def symmetry(s, tol):
    info = symmetry_info(s, tol)
    return info['space_group'], info['point_group']


def align(polar, parent, symprec=DEFAULT_SYMPREC, strain_limit=0.10, max_atoms=100):
    if not polar.is_ordered or not parent.is_ordered:
        raise ValueError('disordered_structure')
    if polar.composition.reduced_composition != parent.composition.reduced_composition:
        raise ValueError('composition_mismatch')
    sg_p, pg_p = symmetry(polar, symprec)
    sg_n, pg_n = symmetry(parent, symprec)
    if pg_p not in POLAR or pg_n in POLAR:
        raise ValueError(f'endpoint_symmetry: {sg_p}/{pg_p} -> {sg_n}/{pg_n}')
    if len(polar)>max_atoms:
        raise ValueError('atom_limit')
    # Preserve the input polar cell/basis; only transform the reference.
    if len(parent)>len(polar):
        parent = parent.get_primitive_structure(tolerance=symprec)
    if len(polar)%len(parent):
        raise ValueError('incompatible_cell_sizes')
    matcher = StructureMatcher(ltol=0.2, stol=0.5, angle_tol=10,
                               primitive_cell=False, scale=True, attempt_supercell=True)
    aligned = matcher.get_s2_like_s1(polar, parent)
    if aligned is None or len(aligned)!=len(polar):
        raise ValueError('alignment_failed')
    z = [s.specie.Z for s in polar]
    if z != [s.specie.Z for s in aligned]:
        raise ValueError('species_mapping_failed')
    f = np.asarray(polar.frac_coords)
    g = np.asarray(aligned.frac_coords)
    lp = np.asarray(polar.lattice.matrix)
    ln = np.asarray(aligned.lattice.matrix)
    # Choose periodic images using the target Cartesian metric.
    delta = np.array([b + aligned.lattice.get_distance_and_image(a,b)[1] - a
                      for a,b in zip(f,g)])
    delta -= delta.mean(axis=0)
    g = f + delta
    c = np.linalg.cholesky(lp @ lp.T)
    x = np.linalg.solve(c, ln)
    log_stretches = 0.5*np.log(np.linalg.eigvalsh(x @ x.T))
    strain_norm = float(np.linalg.norm(log_stretches))
    distances = np.linalg.norm(delta @ ln,axis=1)
    if not np.isfinite(strain_norm) or not np.isfinite(distances).all():
        raise ValueError('nonfinite_geometry')
    if strain_norm > math.log1p(strain_limit)+1e-8:
        raise ValueError(f'target_strain_exceeds_cap: {strain_norm:.6f}')
    # Verify that image choice and common origin shift preserve the reference.
    target = Structure(ln,z,g)
    if symmetry(target,symprec)[1] in POLAR:
        raise ValueError('aligned_target_is_polar')
    return dict(z=z,polar=f.tolist(),parent=g.tolist(),polar_lattice=lp.tolist(),
                parent_lattice=ln.tolist(),polar_sg=sg_p,parent_sg=sg_n,
                formula=polar.composition.reduced_formula,
                rms_displacement=float(np.sqrt(np.mean(distances**2))),
                max_displacement=float(max(distances)),strain_norm=strain_norm)


def prepare(root, out, symprec, strain_limit, max_atoms):
    by_id = defaultdict(list)
    for path in sorted((root/'development'/'smidt').glob('mp-*/seed_*.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        by_id[row['polar_mpid']].append(row)
    if not by_id:
        raise ValueError('No Smidt seeds found under '+str(root))
    records, pairs = [], []
    for mpid, rows in sorted(by_id.items()):
        ids = sorted({r['parent_id'] for r in rows if r.get('parent_id')})
        for parent_id in ids or [None]:
            candidates = [r for r in rows if r.get('parent_id') == parent_id]
            pair_id = f'{mpid}__{parent_id or "missing"}'
            entry = dict(mpid=mpid, parent_id=parent_id, pair_id=pair_id,
                         seed_ids=[r['seed_id'] for r in candidates])
            try:
                if parent_id is None:
                    raise ValueError('missing_parent')
                paths = {}
                for role, mid, source_rows in [('polar_mp', mpid, rows),
                                               ('parent_mp_candidate', parent_id, candidates)]:
                    d = next((d for row in source_rows for d in row['downloads']
                              if d['role']==role and d['id']==mid and d.get('structure_json')),None)
                    if d is None:
                        raise ValueError('missing_'+role)
                    paths[role] = d['structure_json']
                structures = [Structure.from_dict(json.loads((root/paths[r]).read_text(encoding='utf-8')))
                              for r in ['polar_mp','parent_mp_candidate']]
                pair = align(*structures,symprec=symprec,strain_limit=strain_limit,max_atoms=max_atoms)
                pair.update(mpid=mpid,parent_id=parent_id,pair_id=pair_id,
                            seed_ids=entry['seed_ids'],source_paths=paths)
                pairs.append(pair)
                entry.update(status='ready',formula=pair['formula'],rms_displacement=pair['rms_displacement'],
                             max_displacement=pair['max_displacement'],strain_norm=pair['strain_norm'])
            except Exception as exc:
                entry.update(status='held',reason=f'{type(exc).__name__}: {exc}')
            records.append(entry)
            print(pair_id,entry['status'],entry.get('reason',''),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'pairs.json').write_text(json.dumps({'source':'smidt','symprec':symprec,'strain_limit':strain_limit,'pairs':pairs},indent=2),encoding='utf-8')
    ready_ids = {p['mpid'] for p in pairs}
    summary={'n_polar_ids':len(by_id),'n_pairs':len(records),'ready':len(pairs),
             'held':len(records)-len(pairs),'ready_polar_ids':len(ready_ids),
             'held_polar_ids':len(by_id)-len(ready_ids),
             'reasons':dict(Counter(r['reason'].split(':')[0]+': '+r['reason'].split(':')[1].strip() for r in records if r['status']=='held')),
             'records':records}
    (out/'prepare_audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print({k:v for k,v in summary.items() if k!='records'})
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,default=Path('data/generated/stage1/smidt'))
    p.add_argument('--symprec',type=float,default=DEFAULT_SYMPREC)
    p.add_argument('--strain-limit',type=float,default=0.10)
    p.add_argument('--max-atoms',type=int,default=100)
    a=p.parse_args()
    prepare(a.root,a.out,a.symprec,a.strain_limit,a.max_atoms)


if __name__=='__main__':
    main()
