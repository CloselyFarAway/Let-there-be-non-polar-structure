"""Recompute the gauge-dependent parts of a parent database version with the corrected gauge action.

Reads a published version (read only): aligned_pairs (float64 U, E, lattices as built),
polar structures and mode_index (families). Recomputes, per polar condition and with
parent_verifier at the current code:
  * gauge-minimized pair distances (mode_statistics.csv, same columns as the builder)
  * geometry-variant grouping inside each family (same union-find, DEDUP_COORD / DEDUP_STRAIN),
    under the builder's componentwise rule (coordinate and strain minima may come from
    different gauges; the v1 definition) and, as a sensitivity, a same-gauge rule (one gauge
    image satisfies both thresholds).
Families (operation-set relation), verification status and representatives are not
gauge-action dependent and are taken from the source version; this is checked, not assumed:
family ids are compared and the gauge count per condition is compared with mode_index.
Writes a new versioned folder; the source version is never modified.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import os
import sys

import numpy as np

from . import parent_verifier as pv
from .build_parent_database import DEDUP_COORD, DEDUP_STRAIN, GAMMAS, read_structure

SCHEMA = 'stage1_parent_database_regauge/v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head():
    try:
        return subprocess.run([os.environ.get('GIT_EXE', 'git'), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def union(n, pairs):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i, j in pairs:
        parent[find(j)] = find(i)
    return find


def variants(members, same):
    """Builder's variant numbering: groups by union-find root, ordered by first member, per family."""
    n = len(members)
    gfind = union(n, same)
    out = {}
    for fam in dict.fromkeys(members[i]['family_id'] for i in range(n)):
        idx = [i for i in range(n) if members[i]['family_id'] == fam]
        groups = defaultdict(list)
        for i in idx:
            groups[gfind(i)].append(i)
        for k, (_, mem) in enumerate(sorted(groups.items(), key=lambda kv: min(kv[1]))):
            for i in mem:
                out[members[i]['path_id']] = dict(variant_id=f'{fam}.V{k + 1}',
                                                  duplicate_of=members[mem[0]]['path_id'] if i != mem[0] else None)
    return out


def regauge_condition(db, entry, mode):
    rows_in = json.loads((db / entry['aligned_pairs_file']).read_text(encoding='utf-8'))['trajectories']
    # builder order: members in parent_index order of the condition (sorted task ids) == aligned file order
    first = rows_in[0]
    lat0, frac0 = np.asarray(first['lattice'][0], float), np.asarray(first['frac'][0], float)
    polar = read_structure(db / entry['structure_file'])
    ops = pv.cell_operations(polar, pv.PRIMARY)
    from pymatgen.core import Element
    species = [Element.from_Z(int(z)).symbol for z in first['z']]
    gauges = pv.polar_permutations(ops, species, frac0, lat0)
    states = [(np.asarray(r['centered_u_frac'], float), np.asarray(r['log_strain'], float)) for r in rows_in]
    n = len(rows_in)
    pair_rows, comp, same = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            raw, best, gidx = pv.gauge_min_distances(states[i], states[j], gauges, lat0, GAMMAS)
            same_f = rows_in[i]['family_id'] == rows_in[j]['family_id']
            imgs = [states[i]] + [pv.apply_gauge(*states[i], *g) for g in gauges]
            joint_ok = any(pv.distances(x, states[j], lat0, GAMMAS)['coordinate_rms_angstrom'] <= DEDUP_COORD and
                           pv.distances(x, states[j], lat0, GAMMAS)['strain_frobenius'] <= DEDUP_STRAIN for x in imgs)
            if same_f and best['coordinate_rms_angstrom'] <= DEDUP_COORD and best['strain_frobenius'] <= DEDUP_STRAIN:
                comp.append((i, j))
            if same_f and joint_ok:
                same.append((i, j))
            row = dict(polar_condition_id=entry['polar_condition_id'], parent_a=rows_in[i]['path_id'],
                       parent_b=rows_in[j]['path_id'], category_a=rows_in[i]['category'],
                       category_b=rows_in[j]['category'], family_a=rows_in[i]['family_id'],
                       family_b=rows_in[j]['family_id'], same_family=same_f)
            row.update({f'raw_{k}': v for k, v in raw.items()})
            row.update({f'gauge_min_{k}': v for k, v in best.items()})
            row['gauge_min_joint_gamma_1_op_index'] = gidx['joint_gamma_1']
            row['same_gauge_identical_geometry'] = bool(joint_ok)
            pair_rows.append(row)
    return dict(gauges=len(gauges), gauges_v1=mode['n_gauge_operations'],
                componentwise=variants(rows_in, comp), same_gauge=variants(rows_in, same),
                v1={r['path_id']: dict(variant_id=r['variant_id']) for r in rows_in},
                families={r['path_id']: r['family_id'] for r in rows_in}), pair_rows


def legacy_reproduction(db, polar_index, modes, old_pairs):
    """Re-run with the pre-2026-12-15 action (lab-frame rotation, orthogonal conjugation): must reproduce v1."""
    perm0, apply0 = pv.polar_permutations, pv.apply_gauge

    def perm_legacy(polar_ops, species, frac0, lat0, tol=pv.PERM_TOL):
        return [(p, w, np.linalg.inv(lat0) @ w.T @ lat0) for p, w, _ in perm0(polar_ops, species, frac0, lat0, tol)]

    def apply_legacy(u, e, perm, w, rot):
        new = np.empty_like(u)
        new[perm] = u @ w.T
        return new, rot.T @ e @ rot
    pv.polar_permutations, pv.apply_gauge = perm_legacy, apply_legacy
    try:
        worst, n, op = 0., 0, 0
        for e in polar_index:
            if e['aligned_pairs_file']:
                for r in regauge_condition(db, e, modes[e['polar_condition_id']])[1]:
                    o = old_pairs[(r['parent_a'], r['parent_b'])]
                    n += 1
                    worst = max([worst] + [abs(float(o[k]) - r[k]) for k in o
                                           if k.startswith('gauge_min_') and not k.endswith('op_index')])
                    op += str(r['gauge_min_joint_gamma_1_op_index']) != (o['gauge_min_joint_gamma_1_op_index'] or 'None')
    finally:
        pv.polar_permutations, pv.apply_gauge = perm0, apply0
    return dict(pairs=n, max_abs_gauge_min_difference=worst, op_index_mismatches=op,
                reproduces_v1=worst == 0. and op == 0)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--database', type=Path, required=True, help='source version folder (read only)')
    ap.add_argument('--conditions', type=Path, help='frozen multimodal conditions.json (eligibility / representatives check)')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        ap.error('output directory is not empty')
    db = a.database
    polar_index = json.loads((db / 'polar_index.json').read_text(encoding='utf-8'))['polar_conditions']
    modes = {m['polar_condition_id']: m for m in json.loads((db / 'mode_index.json').read_text(encoding='utf-8'))['conditions']}
    parents = {p['parent_id']: p for p in json.loads((db / 'parent_index.json').read_text(encoding='utf-8'))['parents']}
    old_pairs = {(r['parent_a'], r['parent_b']): r for r in csv.DictReader((db / 'mode_statistics.csv').open(encoding='utf-8'))}
    results, pair_rows = {}, []
    for e in polar_index:
        if not e['aligned_pairs_file']:
            continue
        res, rows = regauge_condition(db, e, modes[e['polar_condition_id']])
        results[e['polar_condition_id']] = res
        pair_rows += rows
    # ---- comparisons with the source version
    variant_changes, pair_changes = [], []
    for cid, r in results.items():
        for pid, v1 in r['v1'].items():
            old_dup = parents[pid].get('duplicate_of')
            for rule in ('componentwise', 'same_gauge'):
                nv = r[rule][pid]
                if nv['variant_id'] != v1['variant_id'] or nv['duplicate_of'] != old_dup:
                    variant_changes.append(dict(rule=rule, polar_condition_id=cid, parent_id=pid,
                                                family_id=r['families'][pid], category=parents[pid]['category'],
                                                v1_variant=v1['variant_id'], new_variant=nv['variant_id'],
                                                v1_duplicate_of=old_dup, new_duplicate_of=nv['duplicate_of']))
            if parents[pid].get('family_id') != r['families'][pid]:
                raise SystemExit(f'family id mismatch for {pid}')
    keys = ('gauge_min_coordinate_rms_angstrom', 'gauge_min_strain_frobenius', 'gauge_min_joint_gamma_1')
    for row in pair_rows:
        o = old_pairs[(row['parent_a'], row['parent_b'])]
        for k in ('raw_coordinate_rms_angstrom', 'raw_strain_frobenius'):
            if abs(float(o[k]) - row[k]) > 1e-12:
                raise SystemExit(f'raw distance changed for {row["parent_a"]} / {row["parent_b"]}')
        diff = {k: row[k] - float(o[k]) for k in keys}
        if any(abs(v) > 1e-9 for v in diff.values()):
            pair_changes.append(dict(polar_condition_id=row['polar_condition_id'], parent_a=row['parent_a'],
                                     parent_b=row['parent_b'], same_family=row['same_family'],
                                     **{f'v1_{k}': float(o[k]) for k in keys}, **{f'new_{k}': row[k] for k in keys},
                                     v1_identical_geometry=(row['same_family'] and float(o['gauge_min_coordinate_rms_angstrom']) <= DEDUP_COORD
                                                            and float(o['gauge_min_strain_frobenius']) <= DEDUP_STRAIN),
                                     new_identical_geometry=(row['same_family'] and row['gauge_min_coordinate_rms_angstrom'] <= DEDUP_COORD
                                                             and row['gauge_min_strain_frobenius'] <= DEDUP_STRAIN)))

    def counts(rule):
        fam_var = defaultdict(set)
        for r in results.values():
            for pid, v in (r['v1'] if rule == 'v1' else r[rule]).items():
                fam_var[r['families'][pid]].add(v['variant_id'])
        return dict(families=len(fam_var), geometry_variants=sum(len(v) for v in fam_var.values()),
                    families_with_multiple_variants=sum(len(v) > 1 for v in fam_var.values()),
                    duplicates=sum(1 for r in results.values() for pid, v in
                                   (r[rule].items() if rule != 'v1' else ())
                                   if v['duplicate_of'] is not None) if rule != 'v1' else
                    sum(1 for r in results.values() for pid in r['v1'] if parents[pid].get('duplicate_of')))
    eligibility = None
    if a.conditions:
        conds = json.loads(a.conditions.read_text(encoding='utf-8'))['conditions']
        lookup = {(pid): (cid, r) for cid, r in results.items() for pid in r['v1']}
        rep = []
        for c in conds:
            for f in c['families']:
                cid, r = lookup[f['parent_id']]
                rep.append(dict(polar_condition_id=c['polar_condition_id'], family_id=f['family_id'],
                                representative=f['parent_id'], frozen_variant=f['variant_id'],
                                componentwise_variant=r['componentwise'][f['parent_id']]['variant_id'],
                                same_gauge_variant=r['same_gauge'][f['parent_id']]['variant_id'],
                                representative_is_duplicate_componentwise=r['componentwise'][f['parent_id']]['duplicate_of'] is not None,
                                representative_is_duplicate_same_gauge=r['same_gauge'][f['parent_id']]['duplicate_of'] is not None))
        eligibility = dict(conditions=len(conds), families=len(rep),
                           multi_family_conditions=sum(len(c['families']) > 1 for c in conds),
                           representative_variant_label_changed={rule: sum(x['frozen_variant'] != x[f'{rule}_variant'] for x in rep)
                                                                 for rule in ('componentwise', 'same_gauge')},
                           representative_became_duplicate={rule: sum(x[f'representative_is_duplicate_{rule}'] for x in rep)
                                                            for rule in ('componentwise', 'same_gauge')},
                           note='representatives are chosen per family by source priority and parent_id '
                                '(build_multimodal_inputs.rep_key); variants do not enter the choice', rows=rep)
    summary = dict(
        conditions=len(results), pairs=len(pair_rows),
        legacy_action_reproduction=legacy_reproduction(db, polar_index, modes, old_pairs),
        gauge_count_matches_v1=all(r['gauges'] == r['gauges_v1'] for r in results.values()),
        family_ids_unchanged=True,
        pairs_with_changed_gauge_min=len(pair_changes),
        pairs_identical_geometry_v1=sum(x['v1_identical_geometry'] for x in pair_changes),
        identical_geometry_flips=dict(
            became_identical=sum(x['new_identical_geometry'] and not x['v1_identical_geometry'] for x in pair_changes),
            became_distinct=sum(x['v1_identical_geometry'] and not x['new_identical_geometry'] for x in pair_changes)),
        max_abs_change={k: max((abs(x[f'new_{k}'] - x[f'v1_{k}']) for x in pair_changes), default=0.) for k in keys},
        counts=dict(v1=counts('v1'), componentwise=counts('componentwise'), same_gauge=counts('same_gauge')),
        variant_changes={rule: sum(x['rule'] == rule for x in variant_changes) for rule in ('componentwise', 'same_gauge')},
        eligibility={k: v for k, v in (eligibility or {}).items() if k != 'rows'})
    out = a.out
    out.mkdir(parents=True)
    write_csv(out / 'mode_statistics.csv', pair_rows)
    if pair_changes:
        write_csv(out / 'pair_distance_changes.csv', pair_changes)
    (out / 'variant_changes.json').write_text(json.dumps(variant_changes, indent=1) + '\n', encoding='utf-8', newline='\n')
    (out / 'variant_groups.json').write_text(json.dumps(
        {cid: dict(componentwise=r['componentwise'], same_gauge=r['same_gauge'], v1=r['v1'], gauges=r['gauges'])
         for cid, r in results.items()}, indent=1) + '\n', encoding='utf-8', newline='\n')
    if eligibility:
        (out / 'representatives.json').write_text(json.dumps(eligibility, indent=1) + '\n', encoding='utf-8', newline='\n')
    manifest = dict(schema=SCHEMA, version=out.name, source_version=db.name, git_head=git_head(), command=' '.join(sys.argv),
                    source_sha256={p: sha(db / p) for p in ('mode_index.json', 'polar_index.json', 'parent_index.json',
                                                            'mode_statistics.csv', 'SHA256SUMS.txt')},
                    conditions_sha256=sha(a.conditions) if a.conditions else None,
                    code_sha256={p: sha(Path(__file__).parent / p) for p in ('regauge_parent_database.py', 'parent_verifier.py',
                                                                              'build_parent_database.py')},
                    dedup=dict(coordinate_rms_angstrom=DEDUP_COORD, strain_frobenius=DEDUP_STRAIN),
                    gauge_action='parent_verifier.apply_gauge 2026-12-15: U -> W U (perm); E -> 1/2 log(R^-1 exp(2E) R^-T), '
                                 'R = c^-1 W^T c (Cholesky frame of the polar metric)',
                    summary=summary)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8', newline='\n')
    (out / '.gitattributes').write_text('* -text\n', encoding='utf-8', newline='\n')
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files),
                                        encoding='utf-8', newline='\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
