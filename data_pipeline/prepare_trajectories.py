"""Prepare original Smidt static paths for PolarFlow, with explicit provenance."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import urllib.request

import numpy as np

from models.stage1.validation import symmetry_info

UPSTREAM = '82a2b939922bfd7d5f7e40ed3616dab9f0065a83'
BLOB = '0eb0136b30d43c077329ff1dce40743e6fba2c8c'
URL = ('https://raw.githubusercontent.com/blondegeek/ferroelectric_search_site/'
       + UPSTREAM + '/data_files/workflow_data.json.gz')
TOLERANCES = (0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
LABELS = ['_polar_static'] + [f'_interpolation_{i}_static' for i in range(1,9)] + ['_nonpolar_static']


def read_archive(path, blob=BLOB, url=URL):
    """Cache immutable upstream bytes; fail if they differ from the pinned blob."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    git_hash = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if git_hash != blob:
        raise ValueError('Archive differs from the pinned Git blob; do not overwrite it')
    if not path.exists():
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_bytes(raw)
        tmp.replace(path)
    rows = json.loads(gzip.decompress(raw))
    if not isinstance(rows,list):
        raise ValueError('Expected workflow JSON array')
    return rows, hashlib.sha256(raw).hexdigest()


def compatible(seed, workflow):
    """Historical IDs are associations; formula alone never establishes a match."""
    polar = set(seed.get('historical_polar_ids', [])) | {seed['polar_mpid']}
    parent = set(seed.get('historical_parent_ids', [])) | {seed.get('parent_id')}
    return workflow.get('polar_id') in polar and workflow.get('nonpolar_id') in parent


def source_matches(seed, workflows, by_pair):
    # Explicit workflow association first. If present but inconsistent, hold;
    # do not substitute a different workflow merely to raise coverage.
    refs = sorted({c.get('identifier') for c in seed.get('contributions', [])
                   if str(c.get('identifier','')).startswith('wfid_')})
    if refs:
        return refs, 'contribution_workflow'
    polar = set(seed.get('historical_polar_ids', [])) | {seed['polar_mpid']}
    parent = set(seed.get('historical_parent_ids', [])) | {seed.get('parent_id')}
    ids = sorted({w for p in polar for n in parent for w in by_pair.get((p,n), [])})
    return ids, 'historical_endpoint_pair'


def align_frames(structures):
    from scipy.optimize import linear_sum_assignment
    from pymatgen.core import Element
    first = structures[0]
    if not len(first) or not first.is_ordered:
        raise ValueError('empty_or_disordered')
    species = [str(s.specie) for s in first]
    z = [Element(s.specie.symbol).Z for s in first]
    frac = [np.array(first.frac_coords, dtype=float)]
    lattices = [np.array(first.lattice.matrix, dtype=float)]
    max_steps = []
    for current in structures[1:]:
        if not current.is_ordered or [str(s.specie) for s in current] != species:
            raise ValueError('site_order_or_species_changed')
        l = np.asarray(current.lattice.matrix)
        if (not np.isfinite(l).all() or abs(np.linalg.det(l)) < 1e-8
                or np.linalg.det(l)*np.linalg.det(lattices[0]) <= 0):
            raise ValueError('invalid_or_changed_lattice_handedness')
        f = np.asarray(current.frac_coords)
        if not np.isfinite(f).all():
            raise ValueError('nonfinite_coordinates')
        # Compare fixed site labels against alternative same-species assignments.
        # Never replace the source correspondence with a heuristic permutation.
        previous = frac[-1]
        unwrapped = f.copy()
        for el in sorted(set(species)):
            indices = np.array([i for i,s in enumerate(species) if s == el])
            d = current.lattice.get_all_distances(previous[indices],f[indices])
            ii,jj = linear_sum_assignment(d*d)
            if float(np.trace(d*d) - (d[ii,jj]**2).sum()) > 1e-6:
                raise ValueError('alternate_site_assignment_requires_review')
        for i in range(len(f)):
            _, image = current.lattice.get_distance_and_image(previous[i],f[i])
            unwrapped[i] += image
        max_steps.append(float(np.linalg.norm((unwrapped-previous)@l,axis=1).max()))
        frac.append(unwrapped)
        lattices.append(l)
    if not np.isfinite(frac[0]).all() or not np.isfinite(lattices[0]).all() or abs(np.linalg.det(lattices[0]))<1e-8:
        raise ValueError('invalid_initial_frame')
    return z,np.asarray(frac),np.asarray(lattices),max_steps


def parse_workflow(w, seed):
    from pymatgen.core import Structure, Composition
    if not compatible(seed,w):
        raise ValueError('historical_endpoint_ids_mismatch')
    if w.get('workflow_status') != 'COMPLETED':
        raise ValueError('workflow_not_completed')
    labels = w.get('static_task_labels', [])
    frames = w.get('structures', [])
    if len(labels)!=10 or len(frames)!=10 or set(labels)!=set(LABELS):
        raise ValueError('incomplete_or_unrecognized_static_path')
    order = [labels.index(label) for label in LABELS]
    structures = [Structure.from_dict(frames[i]) for i in order]
    if any(s.composition.reduced_composition != Composition(seed['formula']).reduced_composition
           for s in structures):
        raise ValueError('formula_mismatch')
    z,frac,lattice,steps = align_frames(structures)
    sweep = {}
    for tol in TOLERANCES:
        try:
            p = symmetry_info(structures[0],tol)
            n = symmetry_info(structures[-1],tol)
            sweep[str(tol)] = dict(polar=p, parent=n, polarity_ok=p['polar'] and not n['polar'],
                source_sg_agreement=(p['space_group']==w.get('polar_spacegroup') and
                                     n['space_group']==w.get('nonpolar_spacegroup')))
        except Exception as exc:
            sweep[str(tol)] = dict(error=f'{type(exc).__name__}: {exc}')
    offset = frac-frac[0]
    offset -= offset.mean(axis=1,keepdims=True)
    diagnostics = dict(symmetry_sweep=sweep,
                       max_adjacent_displacement_angstrom=steps,
                       max_centered_internal_displacement_angstrom=float(
                           np.linalg.norm(offset@lattice[0],axis=-1).max()),
                       reported_polar_sg=w.get('polar_spacegroup'),
                       reported_parent_sg=w.get('nonpolar_spacegroup'),
                       source_polar_id=w.get('polar_id'),source_parent_id=w.get('nonpolar_id'))
    if not any(v.get('polarity_ok') for v in sweep.values()):
        return None, dict(diagnostics,reason='endpoint_polarity_unresolved_across_grid')
    record=dict(path_id=w['wfid'],mpid=seed['polar_mpid'],
                formula=structures[0].composition.reduced_formula,
                frame_ids=[w['wfid']+label for label in LABELS],
                times=[i/9 for i in range(10)],z=z,frac=frac.tolist(),lattice=lattice.tolist(),
                source_polar_id=w['polar_id'],source_parent_id=w['nonpolar_id'],
                current_parent_id=seed.get('parent_id') if 'source_metadata' not in seed else None,source_revision=UPSTREAM,
                source_metadata=seed.get('source_metadata',{}),
                source_static_task_labels=LABELS)
    return record,diagnostics


def prepare(seeds, original_rows):
    workflows = {}
    by_pair = defaultdict(list)
    for w in original_rows:
        ident = w.get('wfid')
        if not ident:
            continue
        if ident in workflows:
            raise ValueError('duplicate workflow ID in original archive: '+ident)
        workflows[ident] = w
        by_pair[(w.get('polar_id'),w.get('nonpolar_id'))].append(ident)
    associations = defaultdict(list)
    seed_audit = []
    for seed in seeds:
        ids,method = source_matches(seed,workflows,by_pair)
        entry=dict(seed_id=seed['seed_id'],mpid=seed['polar_mpid'],
                   parent_id=seed.get('parent_id'),method=method,workflow_ids=ids,
                   missing_workflow_ids=[i for i in ids if i not in workflows],
                   incompatible_workflow_ids=[i for i in ids if i in workflows and not compatible(seed,workflows[i])])
        for i in ids:
            if i in workflows and compatible(seed,workflows[i]):
                associations[i].append(seed)
        seed_audit.append(entry)
    records,audit = [],[]
    for ident, matched in sorted(associations.items()):
        entry=dict(path_id=ident,seed_ids=[s['seed_id'] for s in matched],
                   current_polar_ids=sorted({s['polar_mpid'] for s in matched}),
                   current_parent_ids=sorted({str(s.get('parent_id')) for s in matched}))
        try:
            if len(entry['current_polar_ids'])!=1 or len(entry['current_parent_ids'])!=1:
                raise ValueError('conflicting_current_id_associations')
            record,info=parse_workflow(workflows[ident],matched[0])
            entry.update(info)
            if record is None:
                entry['status']='held'
            else:
                record['seed_ids']=entry['seed_ids']
                records.append(record)
                entry['status']='ready'
        except Exception as exc:
            entry.update(status='held',reason=f'{type(exc).__name__}: {exc}')
        audit.append(entry)
        print(ident,entry['status'],entry.get('reason',''),flush=True)
    ready_seeds={s for r in records for s in r['seed_ids']}
    for entry in seed_audit:
        entry['has_ready_path']=entry['seed_id'] in ready_seeds
    summary=dict(n_seed_rows=len(seeds),n_polar_ids=len({s['polar_mpid'] for s in seeds}),
                 n_associated_workflows=len(audit),n_ready_paths=len(records),
                 n_held_workflows=len(audit)-len(records),
                 n_ready_seed_rows=len(ready_seeds),n_seed_rows_without_ready_path=len(seeds)-len(ready_seeds),
                 n_ready_polar_ids=len({r['mpid'] for r in records}),
                 n_ready_frames=sum(len(r['times']) for r in records),
                 held_reasons=dict(Counter(r.get('reason') for r in audit if r['status']=='held')))
    return records,dict(summary=summary,seed_associations=seed_audit,workflow_audit=audit)


DISTORTION_BLOB = 'a4707a38f2d2ac7925a4d34343cff5fe315735f8'
DISTORTION_URL = URL.replace('workflow_data.json.gz','distortions.json.gz')


def full_seeds(metadata, workflows, distortions):
    """Join original records by immutable IDs; never substitute modern structures."""
    def unique(rows,key):
        out={}
        for r in rows:
            ident=key(r)
            if not ident or ident in out:
                raise ValueError('missing or duplicate source identity: '+str(ident))
            out[ident]=r
        return out
    w_by=unique(workflows,lambda r:r.get('wfid'))
    d_by=unique(distortions,lambda r:'cid_'+r['_id']['$oid'])
    m_by=unique(metadata,lambda r:r.get('identifier'))
    seeds=[]; ledger=[]
    for ident in sorted(set(w_by)|set(m_by)):
        w=w_by.get(ident); m=m_by.get(ident); errors=[]
        if w is None or m is None:
            ledger.append(dict(workflow_id=ident,status='held',reasons=['source_join_missing']))
            continue
        data=m.get('data',{})
        p=data.get('polar',{}).get('mpid')
        n=data.get('nonpolar',{}).get('mpid')
        d=d_by.get(w.get('cid'))
        quality=data.get('workflow',{}).get('category')
        status=data.get('workflow',{}).get('status')
        if m.get('project')!='ferroelectrics':
            errors.append('wrong_project')
        if not p or not n or (p,n)!=(w.get('polar_id'),w.get('nonpolar_id')):
            errors.append('metadata_endpoint_id_mismatch')
        if d is None or (d.get('polar_id'),d.get('nonpolar_id'))!=(p,n):
            errors.append('original_distortion_link_mismatch')
        if status!=w.get('workflow_status'):
            errors.append('workflow_status_mismatch')
        if quality!='smooth' or status!='COMPLETED':
            errors.append('outside_initial_smooth_completed_population')
        ledger.append(dict(workflow_id=ident,contribution_id=m.get('id'),distortion_id=w.get('cid'),
                           quality=quality,workflow_status=status,status='held' if errors else 'eligible',
                           reasons=errors))
        if errors:
            continue
        seeds.append(dict(seed_id=m['id'],polar_mpid=p,parent_id=n,formula=m['formula'],
                          historical_polar_ids=[p],historical_parent_ids=[n],
                          contributions=[dict(identifier=ident)],
                          source_metadata=dict(contribution_id=m['id'],distortion_id=w['cid'],
                              quality=quality,reported_distortion=data.get('distortion'),
                              original_calculated_max_distance=w.get('calculated_max_distance'),
                              polarization=w.get('polarization_change_norm'),
                              energies_per_atom=w.get('energies_per_atom'))))
    return seeds,ledger


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,default=Path('data/source_archives/smidt_mpcontribs_full.json'))
    p.add_argument('--distortions',type=Path,default=Path('data/source_archives/distortions.json.gz'))
    p.add_argument('--curated-only',action='store_true',help='Legacy Excel seed ingestion')
    p.add_argument('--root',type=Path,default=Path('data/raw'))
    p.add_argument('--archive',type=Path,default=Path('data/source_archives/workflow_data.json.gz'))
    p.add_argument('--out',type=Path,default=Path('data/generated/stage1/smidt'))
    p.add_argument('--mpid',help='Single polar ID smoke test')
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Output directory is not empty; choose a fresh directory')
    rows,digest=read_archive(a.archive)
    source_info={}
    ledger=[]
    if a.curated_only:
        seeds=[json.loads(path.read_text(encoding='utf-8')) for path in
               sorted((a.root/'development'/'smidt').glob('mp-*/seed_*.json'))]
    else:
        raw=a.metadata.read_bytes()
        metadata=json.loads(raw.decode('utf-8-sig'))
        distortions,ddigest=read_archive(a.distortions,DISTORTION_BLOB,DISTORTION_URL)
        seeds,ledger=full_seeds(metadata,rows,distortions)
        source_info=dict(metadata_sha256=hashlib.sha256(raw).hexdigest(),
                         distortions_sha256=ddigest,distortions_git_blob=DISTORTION_BLOB)
    seeds=[s for s in seeds if a.mpid is None or s['polar_mpid']==a.mpid]
    if not seeds:
        p.error('No matching eligible seed records')
    records,report=prepare(seeds,rows)
    report['source_population_audit']=ledger
    report['population_summary']=dict(Counter(x['status'] for x in ledger))
    provenance=dict(upstream_revision=UPSTREAM,archive_sha256=digest,
                    archive_git_blob=BLOB,source_url=URL,
                    versions={n:version(n) for n in ('pymatgen','spglib','numpy','scipy')},
                    symprec_grid_angstrom=TOLERANCES,angle_tolerance_deg=5.0,
                    curated_only=a.curated_only,**source_info)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'trajectories.json').write_text(json.dumps(dict(provenance=provenance,
              trajectories=records),indent=2,allow_nan=False),encoding='utf-8')
    (a.out/'trajectory_audit.json').write_text(json.dumps(dict(provenance=provenance,
              **report),indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report['summary'],indent=2))


if __name__=='__main__':
    main()
