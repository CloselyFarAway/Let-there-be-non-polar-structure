"""Inventory original Ricci endpoint candidates; build a fixed reviewed benchmark.

No inference of source roles from list order, symmetry alone or current MP IDs.
"""
import argparse
from collections import Counter
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import random

from .audit_source_overlap import canonical_formula, spacegroup_number, load_json
from models.stage1.validation import symmetry_info

BINS=('low','medium','high')


def band(p):
    return 'low' if p<10 else 'medium' if p<50 else 'high'


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def archive_index(root):
    found={}
    for p in sorted(root.glob('development/ricci/*/references/archive_*.json')):
        sid=p.stem.removeprefix('archive_')
        if sid in found and p.read_bytes()!=found[sid].read_bytes():
            raise ValueError('conflicting cached structure: '+sid)
        found[sid]=p
    return found


def candidates(metadata, audit):
    clear={r['contribution_id'] for r in audit['ricci_records']
           if r['status']=='metadata_screen_clear'}
    for r in metadata:
        d=r.get('data',{})
        p=d.get('Polarization',{}).get('value')
        if (r.get('project')=='ferroelectrics_ext' and r['id'] in clear
                and d.get('Information')=='Candidate FE'
                and isinstance(p,(int,float)) and 0<=p<float('inf')):
            yield r


def inspect_structure(path, symprec):
    from pymatgen.core import Structure
    s=Structure.from_dict(json.loads(path.read_text(encoding='utf-8')))
    return dict(path=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                formula=s.composition.reduced_formula,n_atoms=len(s),
                ordered=s.is_ordered,symmetry=symmetry_info(s,symprec))


def build_pair(raw, review, cache, symprec):
    from pymatgen.core import Structure
    from pymatgen.analysis.structure_matcher import StructureMatcher, ElementComparator
    ids={x['id'] for x in raw['structures']}
    p,n=review['polar_structure_id'],review['relaxed_nonpolar_structure_id']
    if p==n or not {p,n}<=ids or not str(review.get('role_evidence','')).strip():
        raise ValueError('explicit source role evidence required')
    # Evidence must distinguish relaxed parent from the initial PSEUDO candidate.
    ps,ns=[Structure.from_dict(json.loads(cache[i].read_text(encoding='utf-8'))) for i in (p,n)]
    if not ps.is_ordered or not ns.is_ordered:
        raise ValueError('disordered endpoint')
    if canonical_formula(ps.composition.reduced_formula)!=canonical_formula(raw['formula']) or ps.composition!=ns.composition:
        raise ValueError('composition_or_cell_multiplicity_mismatch')
    if len(ps)!=len(ns):
        raise ValueError('different atom counts; common-cell mapping required')
    pi,ni=symmetry_info(ps,symprec),symmetry_info(ns,symprec)
    data=raw['data']
    if not pi['polar'] or ni['polar']:
        raise ValueError('endpoint polarity mismatch')
    if pi['space_group']!=spacegroup_number(data['Polar']['spacegroup']) or ni['space_group']!=spacegroup_number(data['Nonpolar']['spacegroup']):
        raise ValueError('reported endpoint space group mismatch')
    # Align reference to polar basis using a permissive mapping, then report
    # mapping diagnostics; no fitted scale is applied to the returned structure.
    matcher=StructureMatcher(ltol=.3,stol=1.,angle_tol=15,primitive_cell=False,
                             scale=False,attempt_supercell=False,comparator=ElementComparator())
    aligned=matcher.get_s2_like_s1(ps,ns,include_ignored_species=False)
    if aligned is None or len(aligned)!=len(ps):
        raise ValueError('common-cell correspondence unresolved')
    if [s.specie.symbol for s in aligned]!=[s.specie.symbol for s in ps]:
        raise ValueError('aligned site species mismatch')
    from data_pipeline.prepare_trajectories import align_frames
    z,frac,lattice,steps=align_frames([ps,aligned])
    return dict(pair_id=raw['id'],mpid=raw['identifier'],formula=ps.composition.reduced_formula,
                polarization=data['Polarization']['value'],polarization_bin=band(data['Polarization']['value']),
                polar_structure_id=p,relaxed_nonpolar_structure_id=n,role_evidence=review['role_evidence'],
                source_hashes={i:hashlib.sha256(cache[i].read_bytes()).hexdigest() for i in (p,n)},
                z=z,polar_frac=frac[0].tolist(),polar_lattice=lattice[0].tolist(),
                reference_frac=frac[1].tolist(),reference_lattice=lattice[1].tolist(),
                reference_sg=ni['space_group'],max_mapping_step_angstrom=steps[0])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',type=Path,default=Path('data/source_archives/ricci_mpcontribs_full.json'))
    p.add_argument('--overlap',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('data/source_archives/ricci_structures'))
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--roles',type=Path,help='Reviewed source role mapping list')
    p.add_argument('--download-missing',action='store_true')
    p.add_argument('--per-bin',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--symprec',type=float,default=.01)
    a=p.parse_args()
    if a.per_bin<1 or a.symprec<=0:
        p.error('invalid settings')
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output directory is not empty')
    metadata,mhash=load_json(a.metadata)
    audit=json.loads(a.overlap.read_text(encoding='utf-8'))
    if audit['provenance']['ricci_sha256']!=mhash:
        raise ValueError('overlap audit does not match metadata')
    if audit['summary']['smidt_metadata_errors'] or audit['summary']['ricci_metadata_errors']:
        # Do not silently treat unparsed source metadata as clean.
        raise ValueError('overlap metadata errors require review before benchmark selection')
    rows=sorted(candidates(metadata,audit),key=lambda r:r['id'])
    cache=archive_index(a.raw)
    a.out.mkdir(parents=True,exist_ok=True)
    cache_dir=a.cache
    for path in sorted(cache_dir.glob('archive_*.json')):
        sid=path.stem.removeprefix('archive_')
        if sid in cache and path.read_bytes()!=cache[sid].read_bytes():
            raise ValueError('conflicting cached structure: '+sid)
        cache[sid]=path
    inventory=[]; template=[]; ready=[]; held=[]
    reviews={}
    if a.roles:
        for r in json.loads(a.roles.read_text(encoding='utf-8')):
            if not r.get('polar_structure_id') and not r.get('relaxed_nonpolar_structure_id'):
                continue
            if r['contribution_id'] in reviews:
                raise ValueError('duplicate reviewed role record')
            reviews[r['contribution_id']]=r
    client=None
    for raw in rows:
        cid=raw['id']
        ids=[x['id'] for x in raw['structures']]
        record=dict(contribution_id=cid,mpid=raw['identifier'],formula=raw['formula'],
                    polarization=raw['data']['Polarization']['value'],structures=[])
        for sid in sorted(set(ids)):
            try:
                if sid not in cache and a.download_missing:
                    if client is None:
                        from mpcontribs.client import Client
                        key=os.getenv('MPCONTRIBS_API_KEY') or os.getenv('MP_API_KEY') or getpass('MPContribs key: ')
                        client=Client(apikey=key)
                    s=client.get_structure(sid)
                    cache_dir.mkdir(parents=True,exist_ok=True)
                    path=cache_dir/('archive_'+sid+'.json')
                    write(path,s.as_dict())
                    cache[sid]=path
                if sid not in cache:
                    raise LookupError('not cached; use --download-missing')
                record['structures'].append(dict(structure_id=sid,**inspect_structure(cache[sid],a.symprec)))
            except Exception as exc:
                record['structures'].append(dict(structure_id=sid,error=f'{type(exc).__name__}: {exc}'))
        inventory.append(record)
        template.append(dict(contribution_id=cid,polar_structure_id=None,
                             relaxed_nonpolar_structure_id=None,role_evidence=''))
        if cid in reviews:
            try:
                ready.append(build_pair(raw,reviews[cid],cache,a.symprec))
            except Exception as exc:
                held.append(dict(contribution_id=cid,reason=f'{type(exc).__name__}: {exc}'))
        else:
            held.append(dict(contribution_id=cid,reason='source_roles_unreviewed'))
    rng=random.Random(a.seed)
    selected=[]; used=set()
    for b in BINS:
        pool=[r for r in ready if r['polarization_bin']==b]
        rng.shuffle(pool)
        count=0
        for r in pool:
            key=canonical_formula(r['formula'])
            if key in used:
                continue
            used.add(key);selected.append(r);count+=1
            if count==a.per_bin:
                break
    counts=Counter(r['polarization_bin'] for r in selected)
    complete=all(counts[b]==a.per_bin for b in BINS)
    provenance=dict(metadata_sha256=mhash,overlap_sha256=hashlib.sha256(a.overlap.read_bytes()).hexdigest(),
                    roles_sha256=hashlib.sha256(a.roles.read_bytes()).hexdigest() if a.roles else None,
                    seed=a.seed,symprec=a.symprec,per_bin=a.per_bin,
                    scope='development benchmark, not independent final test')
    write(a.out/'role_inventory.json',inventory)
    write(a.out/'roles_template.json',template)
    write(a.out/'benchmark_audit.json',dict(provenance=provenance,held=held,
          n_candidates=len(rows),n_reviewed_ready=len(ready),selected_counts=dict(counts),complete=complete))
    if complete:
        write(a.out/'benchmark.json',dict(provenance=provenance,pairs=selected))
    print(json.dumps(dict(n_candidates=len(rows),ready=len(ready),counts=dict(counts),complete=complete),indent=2))


if __name__=='__main__':
    main()
