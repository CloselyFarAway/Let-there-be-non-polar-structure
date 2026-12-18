"""Build the versioned one-to-many polar -> parent database (no model fitting / generation).

Sources (all local; no BCS or MPContribs requests):
  smidt_reference            Smidt workflow endpoints (polar_static -> nonpolar_static), 200 paths
  ricci_relaxed_reference    Ricci published relaxed nonpolar structure (role-resolved records)
  ricci_unrelaxed_candidate  Ricci unrelaxed (pseudo) nonpolar structure, kept separate
  bcs_generated_candidate    BCS PSEUDO minimal-supergroup reconstructions (data/bcs_reconstructed)

A polar condition is one exact polar input structure (content hash) of one
material id. Inputs of the same material that differ (e.g. Ricci polar vs the
Materials Project polar.json submitted to BCS) are separate conditions; their
parents are compared only through the material-level cross-input family check
(BCS parent verified against the Ricci polar input), never pooled as geometries.
Every pair goes through data_pipeline.parent_verifier.verify_pair.
Zhang & Zhu records are not read.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from multiprocessing import Pool
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np

from . import parent_verifier as pv
from .audit_source_overlap import spacegroup_number
from .prepare_ricci_benchmark import DEFAULT_NAME_MAP, source_named_review

SCHEMA = 'stage1_parent_database/v1'
CATEGORIES = ('smidt_reference', 'ricci_relaxed_reference', 'ricci_unrelaxed_candidate', 'bcs_generated_candidate')
DEDUP_COORD = 0.01     # Angstrom, gauge-minimized coordinate RMS for identical geometry
DEDUP_STRAIN = 1e-3    # log-strain Frobenius
GAMMAS = (.1, 1., 10.)
NOISE = dict(alpha=.25, floor_angstrom=.01, site_scale='alpha * (predicted species RMS + floor)',
             expected_centered_rms='sqrt(3 * sum(s_i^2) * (1 - 1/N) / N) (trace of centered_covariance / N)',
             noise_normalized_separation='deferred: no frozen, leakage-controlled polar-only magnitude estimator '
                                         'is part of this database; model-dependent statistics are kept out of it')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head():
    exe = os.environ.get('GIT_EXE', 'git')
    try:
        return subprocess.run([exe, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def smidt_structures(t):
    from pymatgen.core import Structure, Lattice, Element
    species = [Element.from_Z(z).symbol for z in t['z']]
    return (Structure(Lattice(t['lattice'][0]), species, t['frac'][0]),
            Structure(Lattice(t['lattice'][-1]), species, t['frac'][-1]))


def read_structure(path):
    from pymatgen.core import Structure
    p = Path(path)
    if p.suffix == '.json':
        return Structure.from_dict(json.loads(p.read_text(encoding='utf-8')))
    return Structure.from_file(str(p))


# ---------------------------------------------------------------- task execution

def run_task(task):
    warnings.filterwarnings('ignore')
    from pymatgen.core import Structure
    rec = {k: v for k, v in task.items() if k not in ('polar', 'parent')}
    try:
        ps, ns = Structure.from_dict(task['polar']), Structure.from_dict(task['parent'])
        arrays = pv.verify_pair(ps, ns, rec, task.get('reported_polar_sg'), task.get('reported_parent_sg'),
                                source_correspondence=task['category'] == 'smidt_reference')
        agree = rec['checks']['reported_sg_agreement']
        if agree['parent'] is False or agree['polar'] is False:
            rec.update(status='held', reason='reported_measured_sg_disagreement')
        else:
            rec.update(status='verified', reason=None)
        rec['_arrays'] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                          for k, v in arrays.items() if k not in ('polar_ops', 'parent_ops')}
        rec['_parent_ops'] = [(w.tolist(), t.tolist()) for w, t in arrays['parent_ops']]
        rec['_polar_ops'] = [(w.tolist(), t.tolist()) for w, t in arrays['polar_ops']]
    except pv.PairFailure as exc:
        reason = str(exc)
        rec.update(status='held' if reason in pv.HELD_REASONS else 'rejected', reason=reason)
    except Exception as exc:
        rec.update(status='held', reason=f'verifier_error: {type(exc).__name__}: {exc}')
    return rec


def ops_from(lst):
    return [(np.asarray(w, float), np.asarray(t, float)) for w, t in lst]


# ---------------------------------------------------------------- collection

def collect(a):
    """All source records -> (tasks, ledger_only records, polar inputs, provenance)."""
    from pymatgen.core import Structure
    tasks, ledger, polar_inputs = [], [], {}

    def add_polar(mpid, structure, source, source_ref):
        h = pv.structure_hash(structure)
        key = f'{mpid}@{h[:12]}'
        p = polar_inputs.setdefault(key, dict(polar_condition_id=key, mpid=mpid, polar_structure_hash=h,
                                              formula=structure.composition.reduced_formula,
                                              n_sites=len(structure), structure=structure.as_dict(),
                                              input_sources=[]))
        if dict(source=source, ref=source_ref) not in p['input_sources']:
            p['input_sources'].append(dict(source=source, ref=source_ref))
        return key

    # Smidt
    traj = json.loads(a.smidt.read_text(encoding='utf-8'))['trajectories']
    audit = {w['path_id']: w for w in json.loads(a.smidt_audit.read_text(encoding='utf-8'))['workflow_audit']}
    for t in sorted(traj, key=lambda x: x['path_id']):
        ps, ns = smidt_structures(t)
        key = add_polar(t['mpid'], ps, 'smidt_polar_static', t['path_id'])
        w = audit.get(t['path_id'], {})
        tasks.append(dict(task_id=f"smidt:{t['path_id']}", category='smidt_reference', polar_condition_id=key,
                          mpid=t['mpid'], source_refs=dict(path_id=t['path_id'], source_polar_id=t['source_polar_id'],
                                                           source_parent_id=t['source_parent_id'],
                                                           frame_ids=[t['frame_ids'][0], t['frame_ids'][-1]]),
                          reported_polar_sg=w.get('reported_polar_sg'), reported_parent_sg=w.get('reported_parent_sg'),
                          polar=ps.as_dict(), parent=ns.as_dict()))
    # Ricci
    metadata = json.loads(a.ricci_metadata.read_text(encoding='utf-8-sig'))
    names = json.loads(a.ricci_names.read_text(encoding='utf-8'))
    cache = {}
    for p in sorted(a.raw.glob('development/ricci/*/references/archive_*.json')):
        sid = p.stem.removeprefix('archive_')
        if sid in cache and p.read_bytes() != cache[sid].read_bytes():
            raise ValueError('conflicting cached structure: ' + sid)
        cache[sid] = p
    ricci_polar_keys = defaultdict(set)
    for raw in sorted(metadata, key=lambda r: r['id']):
        cid, mpid = raw['id'], raw.get('identifier')
        base = dict(category='ricci_record', contribution_id=cid, mpid=mpid, formula=raw.get('formula'),
                    information=raw.get('data', {}).get('Information'))
        if not all(x['id'] in cache for x in raw['structures']):
            ledger.append(dict(base, task_id=f'ricci:{cid}', status='unresolved_source', reason='structures_not_cached'))
            continue
        review = source_named_review(raw, names, DEFAULT_NAME_MAP)
        if review is None:
            ledger.append(dict(base, task_id=f'ricci:{cid}', status='unresolved_source', reason='source_roles_unresolved'))
            continue
        ps = read_structure(cache[review['polar_structure_id']])
        key = add_polar(mpid, ps, 'ricci_polar', review['polar_structure_id'])
        ricci_polar_keys[mpid].add(key)
        data = raw['data']
        for kind, cat, sid_key, sg_key in (('relaxed', 'ricci_relaxed_reference', 'relaxed_nonpolar_structure_id', 'spacegroup'),
                                           ('unrelaxed', 'ricci_unrelaxed_candidate', 'pseudo_structure_id', 'spacegroup|pseudo')):
            nid = review[sid_key]
            tasks.append(dict(task_id=f'ricci:{cid}:{kind}', category=cat, polar_condition_id=key, mpid=mpid,
                              source_refs=dict(contribution_id=cid, polar_structure_id=review['polar_structure_id'],
                                               nonpolar_structure_id=nid,
                                               source_sha256={review['polar_structure_id']: sha(cache[review['polar_structure_id']]),
                                                              nid: sha(cache[nid])}),
                              reported_polar_sg=spacegroup_number(data['Polar']['spacegroup']),
                              reported_parent_sg=spacegroup_number(data['Nonpolar'][sg_key]),
                              polar=ps.as_dict(), parent=read_structure(cache[nid]).as_dict()))
    # BCS
    bcs = json.loads(a.bcs_audit.read_text(encoding='utf-8'))
    bcs_runs = {}
    for r in bcs['records']:
        mpid = r['mpid']
        folder = a.raw / 'development' / 'ricci' / mpid
        if mpid not in bcs_runs:
            res = json.loads((folder / 'bcs' / 'tol_2.0_symprec_0.01' / 'result.json').read_text(encoding='utf-8'))
            polar_json = folder / 'polar.json'
            ps = read_structure(polar_json)
            bcs_runs[mpid] = dict(config=res['config'], status=res['status'], truncated=res.get('truncated'),
                                  input_sg=res.get('input_sg'), n_candidates=len(res['candidates']),
                                  polar_json_sha256=sha(polar_json),
                                  input_cif_sha256=sha(folder / 'bcs' / 'tol_2.0_symprec_0.01' / 'input.cif'),
                                  key=add_polar(mpid, ps, 'mp_polar_json_bcs_input', 'polar.json'),
                                  polar=ps.as_dict(), candidates=res['candidates'])
        run = bcs_runs[mpid]
        idx = int(r['candidate'].split('_')[1]) - 1
        cand = run['candidates'][idx] if idx < len(run['candidates']) else {}
        refs = dict(candidate=r['candidate'], requested_sg=r.get('requested_sg'), bcs_index=cand.get('index'),
                    bcs_transform=cand.get('transform'), bcs_case=cand.get('case'),
                    audit_status=r['status'], prescreen_347=bool(r['status'] == 'geometry_reconstructed'
                                                                and r.get('reported_nonpolar')
                                                                and r.get('symmetry_check') == 'match'),
                    source_sha256=r.get('source_sha256'), structure=r.get('structure'))
        base = dict(task_id=f"bcs:{mpid}:{r['candidate']}", category='bcs_generated_candidate',
                    polar_condition_id=run['key'], mpid=mpid, source_refs=refs)
        if r['status'] != 'geometry_reconstructed':
            ledger.append(dict(base, status='rejected', reason=f"bcs_audit_{r['status']}",
                               detail=r.get('error')))
            continue
        parent = read_structure(a.bcs_root / r['structure']).as_dict()
        tasks.append(dict(base, reported_polar_sg=run['input_sg'], reported_parent_sg=r['reported_sg'],
                          polar=run['polar'], parent=parent))
        for rkey in sorted(ricci_polar_keys.get(mpid, ())):
            tasks.append(dict(task_id=f"cross:{mpid}:{r['candidate']}->{rkey}", category='cross_input_check',
                              polar_condition_id=rkey, mpid=mpid, source_refs=dict(refs, bcs_polar_condition_id=run['key']),
                              reported_polar_sg=None, reported_parent_sg=r['reported_sg'],
                              polar=polar_inputs[rkey]['structure'], parent=parent))
    for v in bcs_runs.values():
        v.pop('polar'); v.pop('candidates')
    return tasks, ledger, polar_inputs, bcs_runs


# ---------------------------------------------------------------- families / statistics

def build_modes(cond_id, members):
    """members: verified records of one condition (with _arrays/_parent_ops). Returns mode index + pair rows."""
    first = members[0]['_arrays']
    lat0 = np.asarray(first['lattice'][0])
    frac0 = np.asarray(first['frac'][0])
    polar_ops = ops_from(members[0]['_polar_ops'])
    gauges = pv.polar_permutations(polar_ops, first['species'], frac0, lat0)
    states = [(np.asarray(m['_arrays']['u']), np.asarray(m['_arrays']['e'])) for m in members]
    hs = [ops_from(m['_parent_ops']) for m in members]
    n = len(members)
    # families: union-find on gauge-equivalent operation sets
    fam = list(range(n))
    witness = {}

    def find(i):
        while fam[i] != i:
            i = fam[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            w = pv.relate(hs[i], hs[j], polar_ops, 'equal')
            if w is not None:
                fam[find(j)] = find(i)
                witness[(i, j)] = w
    roots = sorted({find(i) for i in range(n)}, key=lambda r: min(k for k in range(n) if find(k) == r))
    fam_id = {r: f'{cond_id}#F{k + 1}' for k, r in enumerate(roots)}
    # identical geometries (gauge-minimized)
    pair_rows, geo = [], list(range(n))

    def gfind(i):
        while geo[i] != i:
            i = geo[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            raw, best, gidx = pv.gauge_min_distances(states[i], states[j], gauges, lat0, GAMMAS)
            same_f = find(i) == find(j)
            if same_f and best['coordinate_rms_angstrom'] <= DEDUP_COORD and best['strain_frobenius'] <= DEDUP_STRAIN:
                geo[gfind(j)] = gfind(i)
            row = dict(polar_condition_id=cond_id, parent_a=members[i]['parent_id'], parent_b=members[j]['parent_id'],
                       category_a=members[i]['category'], category_b=members[j]['category'],
                       family_a=fam_id[find(i)], family_b=fam_id[find(j)], same_family=same_f,
                       parent_sg_a=members[i]['parent_sg'], parent_sg_b=members[j]['parent_sg'])
            row.update({f'raw_{k}': v for k, v in raw.items()})
            row.update({f'gauge_min_{k}': v for k, v in best.items()})
            row['gauge_min_joint_gamma_1_op_index'] = gidx['joint_gamma_1']
            row['noise_normalized_separation'] = 'deferred'
            pair_rows.append(row)
    families = []
    for r in roots:
        idx = [i for i in range(n) if find(i) == r]
        groups = defaultdict(list)
        for i in idx:
            groups[gfind(i)].append(i)
        variants = []
        for k, (g, mem) in enumerate(sorted(groups.items(), key=lambda kv: min(kv[1]))):
            vid = f'{fam_id[r]}.V{k + 1}'
            for i in mem:
                members[i]['family_id'], members[i]['variant_id'] = fam_id[r], vid
                members[i]['duplicate_of'] = members[mem[0]]['parent_id'] if i != mem[0] else None
            variants.append(dict(variant_id=vid, parents=[members[i]['parent_id'] for i in mem],
                                 categories=sorted({members[i]['category'] for i in mem})))
        families.append(dict(family_id=fam_id[r], parent_sg=sorted({members[i]['parent_sg'] for i in idx}),
                             parent_operations_in_polar_cell=len(hs[r]), polar_operations=len(polar_ops),
                             operation_ratio=len(hs[r]) / len(polar_ops),
                             parents=[members[i]['parent_id'] for i in idx],
                             categories=dict(Counter(members[i]['category'] for i in idx)),
                             n_geometry_variants=len(variants), variants=variants,
                             embedding_witness_to_first={members[j]['parent_id']: dict(polar_op_index=w[0], shift_frac=w[1])
                                                         for (i, j), w in witness.items() if find(i) == r}))
    # proper supergroup relations between families (diagnostic)
    rel = []
    for fa in roots:
        for fb in roots:
            if fa != fb and pv.relate(hs[fa], hs[fb], polar_ops, 'sub') is not None:
                rel.append(dict(subgroup_family=fam_id[fa], supergroup_family=fam_id[fb]))
    return dict(polar_condition_id=cond_id, polar_operations=len(polar_ops),
                polar_invariant_dimension=int(pv.invariant_basis(polar_ops).shape[1]),
                n_gauge_operations=len(gauges), families=families, family_subgroup_relations=rel), pair_rows


def write_json(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (json.dumps(obj, separators=(',', ':'), allow_nan=False) if compact
            else json.dumps(obj, indent=1, allow_nan=False))
    path.write_text(text + '\n', encoding='utf-8', newline='\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smidt', type=Path, default=Path('data/generated/stage1/smidt_full/trajectories.json'))
    ap.add_argument('--smidt-audit', type=Path, default=Path('data/generated/stage1/smidt_full/trajectory_audit.json'))
    ap.add_argument('--ricci-metadata', type=Path, default=Path('data/source_archives/ricci_mpcontribs_full.json'))
    ap.add_argument('--ricci-names', type=Path, default=Path('data/source_archives/ricci_structure_names.json'))
    ap.add_argument('--ricci-reference', type=Path,
                    default=Path('stage1_extension_results/ricci_verify_2026-12-12/relaxed_reference_paths.json'))
    ap.add_argument('--bcs-audit', type=Path, default=Path('data/bcs_reconstructed/audit.json'))
    ap.add_argument('--bcs-root', type=Path, default=Path('data/bcs_reconstructed'))
    ap.add_argument('--raw', type=Path, default=Path('data/raw'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--limit-mpids', type=int, help='smoke test: only the first N material ids per source')
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        ap.error('output directory is not empty')
    tasks, ledger, polar_inputs, bcs_runs = collect(a)
    if a.limit_mpids:
        keep = set()
        for cat in CATEGORIES:
            keep |= set(sorted({t['mpid'] for t in tasks if t['category'] == cat})[:a.limit_mpids])
        tasks = [t for t in tasks if t['mpid'] in keep]
        ledger = [r for r in ledger if r.get('mpid') in keep]
    print(f'{len(tasks)} verification tasks, {len(ledger)} ledger-only records', flush=True)
    with Pool(a.workers) as pool:
        results = []
        for k, r in enumerate(pool.imap(run_task, tasks, chunksize=4), 1):
            results.append(r)
            if k % 100 == 0:
                print(k, flush=True)
    for r in results:
        r['parent_id'] = r['task_id']
    pair_results = [r for r in results if r['category'] != 'cross_input_check']
    cross = [r for r in results if r['category'] == 'cross_input_check']

    # regression against previously published Smidt / Ricci arrays
    traj = {t['path_id']: t for t in json.loads(a.smidt.read_text(encoding='utf-8'))['trajectories']}
    ricci_ref = {t['contribution_id']: t for t in
                 json.loads(a.ricci_reference.read_text(encoding='utf-8'))['trajectories']}
    for r in pair_results:
        if r['status'] == 'rejected' or '_arrays' not in r:
            continue
        src = None
        if r['category'] == 'smidt_reference':
            src = traj[r['source_refs']['path_id']]
            sf, sl = np.asarray(src['frac']), np.asarray(src['lattice'])
            sf, sl = sf[[0, -1]], sl[[0, -1]]
        elif r['category'] == 'ricci_relaxed_reference' and r['source_refs']['contribution_id'] in ricci_ref:
            src = ricci_ref[r['source_refs']['contribution_id']]
            sf, sl = np.asarray(src['frac']), np.asarray(src['lattice'])
        if src is None:
            continue
        su = sf[1] - sf[0]
        su -= su.mean(axis=0)
        u = np.asarray(r['_arrays']['u'])
        e = np.asarray(r['_arrays']['e'])
        se = pv.strain_from_lattices(sl[0], sl[1])
        lat0 = np.asarray(r['_arrays']['lattice'][0])
        r['regression_vs_published'] = dict(
            same_site_order=bool(np.allclose(np.asarray(r['_arrays']['frac'][0]), sf[0], atol=1e-9)),
            max_site_displacement_difference_angstrom=float(np.linalg.norm((u - su) @ lat0, axis=1).max()),
            strain_difference_frobenius=float(np.linalg.norm(e - se)))

    # conditions, families
    by_cond = defaultdict(list)
    for r in pair_results:
        by_cond[r['polar_condition_id']].append(r)
    mode_entries, pair_rows = [], []
    for cid in sorted(by_cond):
        members = [r for r in by_cond[cid] if r['status'] == 'verified']
        if members:
            m, rows = build_modes(cid, members)
            mode_entries.append(m)
            pair_rows += rows
    fam_lookup = {f['family_id']: f for m in mode_entries for f in m['families']}
    # material-level cross-input family correspondence (BCS parent in the Ricci polar chart)
    cross_out = []
    ricci_members = defaultdict(list)
    for r in pair_results:
        if r['status'] == 'verified' and r['category'].startswith('ricci_'):
            ricci_members[r['polar_condition_id']].append(r)
    for x in cross:
        row = dict(task_id=x['task_id'], mpid=x['mpid'], ricci_polar_condition_id=x['polar_condition_id'],
                   bcs_polar_condition_id=x['source_refs']['bcs_polar_condition_id'],
                   bcs_candidate=x['source_refs']['candidate'], status=x['status'], reason=x.get('reason'),
                   parent_sg=x.get('parent_sg'), matches_ricci_families=[], matching_categories=[])
        if x['status'] == 'verified':
            h = ops_from(x['_parent_ops'])
            p_ops = ops_from(x['_polar_ops'])
            for m in ricci_members.get(x['polar_condition_id'], ()):
                if pv.relate(h, ops_from(m['_parent_ops']), p_ops, 'equal') is not None:
                    row['matches_ricci_families'].append(m.get('family_id'))
                    row['matching_categories'].append(m['category'])
            row['matches_ricci_families'] = sorted(set(row['matches_ricci_families']))
            row['matching_categories'] = sorted(set(row['matching_categories']))
            row['dmax_angstrom_includes_polar_input_difference'] = x.get('dmax_angstrom')
        cross_out.append(row)

    # ---------------------------------------------------------------- write
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    smidt_mpids = {t['mpid'] for t in traj.values()}
    ricci_mpids = {r.get('identifier') for r in json.loads(a.ricci_metadata.read_text(encoding='utf-8-sig'))}
    polar_index = []
    for cid, p in sorted(polar_inputs.items()):
        recs = by_cond.get(cid, [])
        if not recs and not any(r.get('polar_condition_id') == cid for r in ledger):
            continue
        ver = [r for r in recs if r['status'] == 'verified']
        fams = {r['family_id'] for r in ver}
        variants = {r['variant_id'] for r in ver}
        sources = {s['source'] for s in p['input_sources']}
        scope = []
        if 'smidt_polar_static' in sources:
            scope.append('Smidt workflow endpoints for this polar input (historical workflow_data archive)')
        if 'ricci_polar' in sources:
            scope.append('Ricci MPContribs record: published relaxed and unrelaxed nonpolar structures')
        if 'mp_polar_json_bcs_input' in sources:
            run = bcs_runs[p['mpid']]
            scope.append(f"BCS PSEUDO {run['config']['search']}, maxdelta {run['config']['maxdelta']} A, "
                         f"max_candidates {run['config']['max_candidates']}, status {run['status']}, "
                         f"truncated {run['truncated']}")
        ledger_c = [r for r in ledger if r.get('polar_condition_id') == cid]
        polar_index.append(dict(
            polar_condition_id=cid, mpid=p['mpid'], formula=p['formula'], n_sites=p['n_sites'],
            polar_structure_hash=p['polar_structure_hash'], input_sources=p['input_sources'],
            polar_sg=next((r['polar_sg'] for r in recs if r.get('polar_sg')), None),
            structure_file=f"structures/polar/{cid.replace('@', '_')}.json",
            aligned_pairs_file=f"aligned_pairs/{cid.replace('@', '_')}.json" if ver else None,
            n_raw_candidates=len(recs) + len(ledger_c),
            n_verified_geometries=len(ver), n_distinct_geometries=len(variants), n_parent_families=len(fams),
            n_held=sum(r['status'] == 'held' for r in recs),
            n_rejected=sum(r['status'] == 'rejected' for r in recs) + len(ledger_c),
            verified_by_category=dict(Counter(r['category'] for r in ver)),
            families_by_category={c: len({r['family_id'] for r in ver if r['category'] == c})
                                  for c in sorted({r['category'] for r in ver})},
            parent_sg=sorted({r['parent_sg'] for r in ver}),
            material_in_sources=dict(smidt=p['mpid'] in smidt_mpids, ricci=p['mpid'] in ricci_mpids,
                                     bcs=p['mpid'] in bcs_runs),
            search_scope=scope,
            label_completeness='incomplete: observed parents only; unobserved parents are not negative labels; '
                               'a single observed reference does not establish a unique parent',
            physical_validation=('BCS-generated candidates are crystallographic candidates, not DFT-validated'
                                 if 'mp_polar_json_bcs_input' in sources else
                                 'DFT-derived source structures; endpoint-linear paths are not minimum-energy paths')))
    for p in polar_index:
        write_json(out / p['structure_file'], polar_inputs[p['polar_condition_id']]['structure'], compact=True)
    parent_index, aligned = [], defaultdict(list)
    task_parent = {t['task_id']: t['parent'] for t in tasks}
    for r in pair_results:
        if r['status'] == 'rejected':
            continue
        entry = {k: v for k, v in r.items() if not k.startswith('_') and k not in ('checks',)}
        entry['checks'] = r.get('checks')
        entry['source_structure_file'] = f"structures/parents/{r['task_id'].replace(':', '_').replace('/', '_')}.json"
        write_json(out / entry['source_structure_file'], task_parent[r['task_id']], compact=True)
        parent_index.append(entry)
        if r['status'] == 'verified':
            arr = r['_arrays']
            aligned[r['polar_condition_id']].append(dict(
                path_id=r['parent_id'], mpid=r['mpid'], formula=r['formula'], category=r['category'],
                family_id=r['family_id'], variant_id=r['variant_id'], times=[0., 1.], z=arr['z'],
                frac=arr['frac'], lattice=arr['lattice'], centered_u_frac=arr['u'], log_strain=arr['e'],
                path_construction='endpoint_linear_geometric (not a minimum energy or physical switching path)'))
    for cid, rows in aligned.items():
        write_json(out / 'aligned_pairs' / f"{cid.replace('@', '_')}.json", dict(polar_condition_id=cid, trajectories=rows), compact=True)
    held = [{k: v for k, v in r.items() if not k.startswith('_')} for r in pair_results if r['status'] == 'held']
    write_json(out / 'held_candidates.json', dict(note='possibly valid; needs review before any use', records=held))
    ledger_all = ([{k: v for k, v in r.items() if not k.startswith('_')} for r in pair_results] + ledger)
    write_json(out / 'parent_index.json', dict(schema=SCHEMA, parents=parent_index))
    write_json(out / 'polar_index.json', dict(schema=SCHEMA, polar_conditions=polar_index))
    write_json(out / 'mode_index.json', dict(schema=SCHEMA, dedup=dict(coordinate_rms_angstrom=DEDUP_COORD,
                                                                       strain_frobenius=DEDUP_STRAIN,
                                                                       note='identical geometry only; families are never merged by distance'),
                                             conditions=mode_entries, cross_input_family_correspondence=cross_out))
    if pair_rows:
        with open(out / 'mode_statistics.csv', 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(pair_rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(pair_rows)
    else:
        (out / 'mode_statistics.csv').write_text('', encoding='utf-8')
    summary = summarize(pair_results, ledger, polar_index, mode_entries, cross_out, fam_lookup)
    write_json(out / 'verification_ledger.json', dict(schema=SCHEMA, summary=summary, records=ledger_all,
                                                      cross_input_checks=[{k: v for k, v in r.items()
                                                                           if not k.startswith('_')} for r in cross]))
    inputs = dict(smidt=a.smidt, smidt_audit=a.smidt_audit, ricci_metadata=a.ricci_metadata, ricci_names=a.ricci_names,
                  ricci_reference_regression=a.ricci_reference, bcs_audit=a.bcs_audit)
    manifest = dict(
        schema=SCHEMA, version=out.name, git_head=git_head(), command=' '.join(sys.argv),
        code_sha256={p: sha(Path(__file__).parent / p) for p in ('build_parent_database.py', 'parent_verifier.py',
                                                                  'verify_ricci_pairs.py', 'prepare_trajectories.py')},
        inputs={k: dict(path=v.as_posix(), sha256=sha(v)) for k, v in inputs.items()},
        bcs_structures='data/bcs_reconstructed/<mpid>/*.cif (per-candidate source_sha256 in ledger; no new BCS requests)',
        bcs_runs=bcs_runs,
        versions={n: version(n) for n in ('pymatgen', 'spglib', 'numpy', 'scipy')},
        parameters=dict(symprecs=pv.SYMPRECS, primary_symprec=pv.PRIMARY, angle_tolerance_deg=pv.ANGLE_TOL,
                        matcher=pv.MATCHER, strain_cap_frobenius=pv.STRAIN_CAP, metric_tolerance=pv.METRIC_TOL,
                        reconstruction_tolerance=pv.RECON_TOL, op_tolerance_frac=pv.OP_TOL,
                        permutation_tolerance_angstrom=pv.PERM_TOL, dedup_coordinate_rms_angstrom=DEDUP_COORD,
                        dedup_strain_frobenius=DEDUP_STRAIN, joint_metric=dict(ell_angstrom=1., gamma_primary=1.,
                                                                               gamma_sensitivity=GAMMAS,
                                                                               note='diagnostic defaults, not energy-calibrated'),
                        noise=NOISE, held_reasons=sorted(pv.HELD_REASONS), limit_mpids=a.limit_mpids),
        definitions=dict(
            polar_condition='one exact polar input structure (content hash) of one material id',
            parent_family='parent operation set in the polar cell, up to polar-operation conjugation and shift '
                          'along polar-invariant directions; space-group number alone is not a family key',
                          geometry_variant='distinct verified geometry within a family (gauge-minimized coordinate RMS > '
                                           f'{DEDUP_COORD} A or strain > {DEDUP_STRAIN})',
            categories=CATEGORIES),
        isolation='Zhang & Zhu (2025) records are not read by this builder and are not used for any threshold',
        disclaimer='Not a complete enumeration of physically possible parents. BCS-derived parents are '
                   'crystallographic candidates, not DFT-validated ground truth. Ricci unrelaxed candidates are '
                   'separate from approved relaxed training references pending eligibility review.',
        summary=summary)
    write_json(out / 'manifest.json', manifest)
    (out / '.gitattributes').write_text('* -text\n', encoding='utf-8', newline='\n')
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files),
                                        encoding='utf-8', newline='\n')
    print(json.dumps(summary, indent=1))


def summarize(pair_results, ledger, polar_index, mode_entries, cross_out, fam_lookup):
    s = dict(by_category={})
    for cat in CATEGORIES:
        rs = [r for r in pair_results if r['category'] == cat]
        ls = [r for r in ledger if r['category'] == cat]
        s['by_category'][cat] = dict(
            records=len(rs) + len(ls), verified=sum(r['status'] == 'verified' for r in rs),
            held=sum(r['status'] == 'held' for r in rs),
            rejected=sum(r['status'] == 'rejected' for r in rs) + len(ls),
            reasons=dict(Counter(r['reason'] for r in rs + ls if r['status'] != 'verified')),
            strain_cap_flagged_verified=sum(r['status'] == 'verified' and r.get('exceeds_model_strain_cap') for r in rs),
            verified_via_alternative_correspondence=sum(
                r['status'] == 'verified' and r.get('common_cell', {}).get('correspondence') == 'polar_consistent_alternative'
                for r in rs))
    bcs = [r for r in pair_results if r['category'] == 'bcs_generated_candidate']
    s['bcs_prescreen_347'] = dict(Counter(r['status'] for r in bcs if r['source_refs']['prescreen_347']))
    s['bcs_other_reconstructed'] = dict(Counter(r['status'] for r in bcs if not r['source_refs']['prescreen_347']))
    s['ricci_records_unresolved'] = dict(Counter(r['reason'] for r in ledger if r['category'] == 'ricci_record'))
    reg = [r['regression_vs_published'] for r in pair_results if 'regression_vs_published' in r]
    s['regression_vs_published'] = dict(
        n=len(reg), same_site_order=sum(x['same_site_order'] for x in reg),
        max_site_difference_angstrom=max((x['max_site_displacement_difference_angstrom'] for x in reg), default=None),
        max_strain_difference=max((x['strain_difference_frobenius'] for x in reg), default=None))
    with_ver = [p for p in polar_index if p['n_verified_geometries']]
    s['polar_conditions'] = dict(total=len(polar_index), with_verified_parent=len(with_ver),
                                 families_per_condition=dict(sorted(Counter(p['n_parent_families'] for p in with_ver).items())),
                                 distinct_geometries_per_condition=dict(sorted(Counter(p['n_distinct_geometries'] for p in with_ver).items())),
                                 multi_family_conditions=sum(p['n_parent_families'] >= 2 for p in with_ver),
                                 materials=len({p['mpid'] for p in polar_index}),
                                 materials_with_multiple_conditions=sum(v > 1 for v in Counter(p['mpid'] for p in polar_index).values()))
    s['families'] = dict(total=len(fam_lookup),
                         by_category_mix=dict(Counter('+'.join(sorted(f['categories'])) for f in fam_lookup.values())),
                         with_multiple_variants=sum(f['n_geometry_variants'] > 1 for f in fam_lookup.values()),
                         subgroup_relations=sum(len(m['family_subgroup_relations']) for m in mode_entries))
    s['cross_input'] = dict(checks=len(cross_out), verified=sum(x['status'] == 'verified' for x in cross_out),
                            matching_a_ricci_family=sum(bool(x['matches_ricci_families']) for x in cross_out),
                            matching_ricci_relaxed=sum('ricci_relaxed_reference' in x['matching_categories'] for x in cross_out),
                            materials=len({x['mpid'] for x in cross_out}))
    return s


if __name__ == '__main__':
    main()
