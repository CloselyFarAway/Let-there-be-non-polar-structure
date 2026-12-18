"""Per-fold audit of training-only Ricci expansion membership -> frozen manifest.

For every grouped fold, each verified Ricci endpoint pair is checked against
  * held-out Smidt paths (that fold's outer evaluation + the historical test):
    reduced composition, polar ID, known ID alias (raw manifest history,
    polar and parent IDs), composition/alias union-find group, and structure
    match of the polar or the nonpolar endpoint;
  * Smidt training paths of that fold (cohort D = development - outer):
    the same material/structure only (polar ID, known alias, structure match).
    A different polymorph with the same composition is an independent sample
    and is kept;
  * other Ricci records (fold independent): structure duplicates.
Exclusion reasons are recorded per fold; membership is never chosen to make
folds differ. Output: membership.json (stage1_training_expansion/v1, read by
models.stage1.training_expansion) and audit_report.json.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from data_pipeline.audit_source_overlap import alias_index, aliases, canonical_formula

FOLDS = ('fold_1', 'fold_2', 'fold_3')
MATCHER = dict(ltol=.2, stol=.3, angle_tol=5., primitive_cell=True, scale=True, attempt_supercell=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes().decode('utf-8-sig'))


def endpoint(r, frame):
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(r['lattice'][frame]), r['z'], r['frac'][frame])


def ids_of(r, lookup):
    """Known aliases of every polar/parent identifier carried by a path record."""
    out = set()
    for key in ('mpid', 'source_polar_id', 'source_parent_id', 'current_parent_id'):
        out |= aliases(r.get(key), lookup)
    return out


def union_groups(rows, lookup):
    """Composition + polar-alias union-find over Smidt and Ricci rows together
    (same rule as grouped_folds.alias_groups)."""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(rows):
        for key in [('formula', canonical_formula(r['formula']))] + [('id', v) for v in aliases(r['mpid'], lookup)]:
            if key in seen:
                parent[root(i)] = root(seen[key])
            else:
                seen[key] = i
    return [root(i) for i in range(len(rows))]


def audit(smidt_paths, fold_manifest, raw_manifest, ricci_paths):
    smidt = load(smidt_paths)['trajectories']
    ricci = load(ricci_paths)['trajectories']
    fm = load(fold_manifest)
    lookup, _ = alias_index(load(raw_manifest))
    sid = {r['path_id']: r for r in smidt}
    if set(sid) & {r['path_id'] for r in ricci}:
        raise ValueError('Ricci path IDs collide with Smidt path IDs')
    comp = {r['path_id']: canonical_formula(r['formula']) for r in smidt + ricci}
    ident = {r['path_id']: ids_of(r, lookup) for r in smidt + ricci}
    group_root = union_groups(smidt + ricci, lookup)
    group = {r['path_id']: g for r, g in zip(smidt + ricci, group_root)}

    # Structure matches, computed once. The matcher compares species, so only
    # equal reduced compositions can match; other pairs are not fitted.
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(**MATCHER)
    cache = {}

    def st(r, frame):
        k = (r['path_id'], frame)
        if k not in cache:
            cache[k] = endpoint(r, frame)
        return cache[k]

    def structure_match(a, b):
        hits = [name for name, frame in (('polar_endpoint', 0), ('nonpolar_endpoint', -1))
                if sm.fit(st(a, frame), st(b, frame))]
        return hits
    smidt_match, compared = defaultdict(dict), 0
    for r in ricci:
        for s in smidt:
            if comp[r['path_id']] == comp[s['path_id']]:
                compared += 1
                hits = structure_match(r, s)
                if hits:
                    smidt_match[r['path_id']][s['path_id']] = hits
    ricci_dup, ricci_partial, ricci_compared = {}, [], 0
    order = sorted(ricci, key=lambda r: r['path_id'])
    for i, r in enumerate(order):
        for q in order[:i]:
            if comp[r['path_id']] == comp[q['path_id']] or ident[r['path_id']] & ident[q['path_id']]:
                ricci_compared += 1
                hits = structure_match(r, q)
                if hits == ['polar_endpoint', 'nonpolar_endpoint'] and q['path_id'] not in ricci_dup:
                    ricci_dup[r['path_id']] = dict(of=q['path_id'], matched=hits)
                    break
                if hits:
                    ricci_partial.append(dict(a=r['path_id'], b=q['path_id'], matched=hits))

    hist = set(fm['historical_test'])
    dev = set().union(*(fm['folds'][f]['outer_evaluation'] for f in FOLDS))
    folds, report = {}, {}
    for f in FOLDS:
        held = set(fm['folds'][f]['outer_evaluation']) | hist
        train_s = set(fm['folds'][f]['cohorts']['D']['train'])
        if train_s != dev - set(fm['folds'][f]['outer_evaluation']):
            raise ValueError('cohort D is not the full development complement of '+f)
        held_groups = {group[p] for p in held}
        keep, excluded = [], []
        for r in ricci:
            pid = r['path_id']
            reasons = []
            for s in sorted(held):
                if comp[pid] == comp[s]:
                    reasons.append(f'held_out_composition:{s}')
                if r['mpid'] == sid[s]['mpid']:
                    reasons.append(f'held_out_polar_id:{s}')
                elif ident[pid] & ident[s]:
                    reasons.append(f'held_out_alias:{s}')
                for h in smidt_match[pid].get(s, []):
                    reasons.append(f'held_out_structure_{h}:{s}')
            if group[pid] in held_groups and not reasons:
                reasons.append('held_out_alias_group')
            for s in sorted(train_s):
                if r['mpid'] == sid[s]['mpid'] or ident[pid] & ident[s]:
                    reasons.append(f'smidt_training_same_material:{s}')
                for h in smidt_match[pid].get(s, []):
                    reasons.append(f'smidt_training_structure_{h}:{s}')
            if pid in ricci_dup:
                reasons.append('ricci_structure_duplicate_of:'+ricci_dup[pid]['of'])
            if reasons:
                excluded.append(dict(path_id=pid, reason='; '.join(reasons)))
            else:
                keep.append(pid)
        keep.sort()
        excluded.sort(key=lambda e: e['path_id'])
        folds[f] = dict(train=keep, excluded=excluded)
        report[f] = dict(train=len(keep), excluded=len(excluded),
                         membership_sha256=hashlib.sha256('\n'.join(keep).encode()).hexdigest(),
                         reason_counts=count_reasons(excluded))
    base = set(folds['fold_1']['train'])
    differences = {f: dict(only_here=sorted(set(folds[f]['train']) - base), missing_here=sorted(base - set(folds[f]['train'])))
                   for f in FOLDS[1:]}
    membership = dict(schema='stage1_training_expansion/v1', path_kind='linear',
                      provenance=dict(base_paths_sha256=digest(smidt_paths), fold_manifest_sha256=digest(fold_manifest),
                                      extra_paths_sha256=digest(ricci_paths), raw_manifest_sha256=digest(raw_manifest)),
                      folds=folds)
    summary = dict(ricci_records=len(ricci), smidt_records=len(smidt),
                   structure_pairs_compared_ricci_smidt=compared,
                   structure_pairs_compared_ricci_ricci=ricci_compared,
                   ricci_smidt_structure_matches={k: v for k, v in smidt_match.items() if v},
                   ricci_internal_duplicates=ricci_dup,
                   ricci_internal_partial_matches=ricci_partial,
                   folds=report, fold_differences_vs_fold_1=differences,
                   identical_membership_all_folds=all(folds[f]['train'] == folds['fold_1']['train'] for f in FOLDS),
                   matcher=MATCHER,
                   rules=dict(held_out='composition, polar ID, known alias (polar/parent, raw manifest), '
                                       'composition+alias union-find group, structure (polar or nonpolar endpoint)',
                              smidt_training='same material: polar ID or known alias, or structure match '
                                             '(same-composition polymorphs kept)',
                              ricci_internal='both endpoints structure-match an earlier (sorted path_id) Ricci record',
                              structure_note='StructureMatcher compares species, so only equal reduced compositions '
                                             'can match; the count of compared pairs is reported'))
    return membership, summary


def count_reasons(excluded):
    c = defaultdict(int)
    for e in excluded:
        for kind in {x.split(':')[0] for x in e['reason'].split('; ')}:
            c[kind] += 1
    return dict(sorted(c.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--smidt-paths', type=Path, default=Path('data/generated/stage1/smidt_full/trajectories.json'))
    p.add_argument('--folds', type=Path, default=Path('trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json'))
    p.add_argument('--manifest', type=Path, default=Path('data/raw/manifest.json'))
    p.add_argument('--ricci-paths', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('output exists')
    membership, summary = audit(a.smidt_paths, a.folds, a.manifest, a.ricci_paths)
    summary['provenance'] = dict(membership['provenance'], smidt_paths=str(a.smidt_paths), folds=str(a.folds),
                                 manifest=str(a.manifest), ricci_paths=str(a.ricci_paths))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'membership.json').write_text(json.dumps(membership, indent=1)+'\n', encoding='utf-8')
    (a.out/'audit_report.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict((k, summary[k]) for k in ('folds', 'identical_membership_all_folds',
                                                   'structure_pairs_compared_ricci_smidt',
                                                   'structure_pairs_compared_ricci_ricci')), indent=2))


if __name__ == '__main__':
    main()
