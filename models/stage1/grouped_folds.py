"""Grouped 3-fold membership: independent verification and fixed-budget cohorts.

The canonical manifest (trajectory_audit_results/grouped_3fold/
grouped_3fold_splits.json) lists exact path IDs; nothing here re-splits.
Verification recomputes endpoint dmax from the raw trajectories (float64,
data_pipeline.distortion_database.metrics) and composition + known-alias
groups from the raw manifest (same union-find rule as fixed_split), then
checks every membership and bound claim of the fold manifest against them.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from data_pipeline.audit_source_overlap import alias_index, aliases, canonical_formula
from data_pipeline.distortion_database import metrics

FOLDS = ('fold_1', 'fold_2', 'fold_3')
MODELS = ('A', 'B', 'C', 'D')
BOUNDS = {'A': (None, .1), 'B': (.1, .3), 'C': (.3, None), 'D': (None, None)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def in_bounds(dmax, lower, upper):
    """Lower bound inclusive, upper bound exclusive (Å)."""
    return (lower is None or dmax >= lower) and (upper is None or dmax < upper)


def alias_groups(rows, manifest):
    """Composition + known alias polar IDs, union-find as in fixed_split.

    Returns path_id -> canonical group key (sorted member path IDs joined),
    independent of row order and of any group numbering in derived tables.
    """
    lookup, _ = alias_index(manifest)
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
    members = defaultdict(list)
    for i, r in enumerate(rows):
        members[root(i)].append(r['path_id'])
    key = {k: '|'.join(sorted(v)) for k, v in members.items()}
    return {r['path_id']: key[root(i)] for i, r in enumerate(rows)}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify(folds_file, paths_file, split_file, manifest_file):
    """Independent checks of the fold manifest; returns a JSON-able report."""
    fm = load(folds_file)
    prov = fm['provenance']
    hashes = dict(paths=digest(paths_file), split=digest(split_file), manifest=digest(manifest_file),
                  folds=digest(folds_file))
    checks = dict(paths_sha256_matches=hashes['paths'] == prov['paths_sha256'],
                  split_sha256_matches=hashes['split'] == prov['original_split_sha256'],
                  manifest_sha256_matches=hashes['manifest'] == prov['manifest_sha256'])
    raw = load(paths_file)['trajectories']
    rows = [metrics(r) for r in raw]
    dmax = {r['path_id']: r['endpoint_dmax'] for r in rows}
    group = alias_groups(rows, load(manifest_file))
    mpid = {r['path_id']: r['mpid'] for r in rows}
    formula = {r['path_id']: canonical_formula(r['formula']) for r in rows}
    split = load(split_file)
    dev = set(split['train']) | set(split['validation'])
    hist = set(split['test'])
    checks['historical_test_equals_original_test'] = set(fm['historical_test']) == hist
    outer = {f: set(fm['folds'][f]['outer_evaluation']) for f in FOLDS}
    owner = {p: f for f in FOLDS for p in outer[f]}
    checks['outer_folds_disjoint'] = sum(map(len, outer.values())) == len(owner)
    checks['outer_folds_cover_development_exactly'] = set(owner) == dev
    checks['no_historical_test_in_outer'] = not (set(owner) & hist)
    for name, label in (('group', group), ('polar_id', mpid), ('composition', formula)):
        fold_of = defaultdict(set)
        for p, f in owner.items():
            fold_of[label[p]].add(f)
        for p in hist:
            fold_of[label[p]].add('historical_test')
        checks[name+'_crossing_partitions'] = sum(len(v) > 1 for v in fold_of.values())
    per_fold = {}
    for f in FOLDS:
        spec = fm['folds'][f]
        rest = dev - outer[f]
        ev = sorted(outer[f])
        band = lambda p: 'low' if dmax[p] < .1 else 'medium' if dmax[p] < .3 else 'high'
        counts = dict(low=sum(band(p) == 'low' for p in ev), medium=sum(band(p) == 'medium' for p in ev),
                      high=sum(band(p) == 'high' for p in ev), paths=len(ev),
                      groups=len({group[p] for p in ev}), polar_ids=len({mpid[p] for p in ev}))
        model = {}
        for m in MODELS:
            c = spec['cohorts'][m]
            lower, upper = BOUNDS[m]
            expected = {p for p in rest if in_bounds(dmax[p], lower, upper)}
            train = set(c['train'])
            margin = min((abs(dmax[p]-b) for p in train for b in (lower, upper) if b is not None), default=None)
            model[m] = dict(train=len(train), bounds_match=(c['min_dmax_angstrom'], c['max_dmax_exclusive_angstrom']) == (lower, upper),
                            equals_recomputed_cohort=train == expected, disjoint_from_outer=not (train & outer[f]),
                            no_historical_test=not (train & hist),
                            train_groups_disjoint_from_outer=not ({group[p] for p in train} & {group[p] for p in outer[f]}),
                            min_distance_to_bound_angstrom=margin,
                            optimizer_updates_at_100_epochs=len(train)*100)
        abc = set().union(*(spec['cohorts'][m]['train'] for m in 'ABC'))
        per_fold[f] = dict(outer_counts=counts, outer_counts_match_manifest=counts == spec['outer_counts'],
                           abc_disjoint=sum(len(spec['cohorts'][m]['train']) for m in 'ABC') == len(abc),
                           abc_union_equals_d=abc == set(spec['cohorts']['D']['train']), models=model)
    ok = (all(v is True for k, v in checks.items() if isinstance(v, bool))
          and all(checks[k] == 0 for k in checks if k.endswith('_crossing_partitions'))
          and all(f['outer_counts_match_manifest'] and f['abc_disjoint'] and f['abc_union_equals_d']
                  and all(all(v for k, v in m.items() if isinstance(v, bool)) for m in f['models'].values())
                  for f in per_fold.values()))
    return dict(passed=ok, hashes=hashes, checks=checks, folds=per_fold,
                development_groups=len({group[p] for p in dev}),
                note='groups recomputed from raw manifest (composition + known alias); dmax recomputed in float64 from raw trajectories')


def fold_cohort(folds_file, fold, model, paths, path_file):
    """(train, outer) (record, Trajectory) lists for fixed-budget training.

    Re-validates membership and bounds at load time; the historical test and
    the outer fold are never returned as training data.
    """
    if fold not in FOLDS or model not in MODELS:
        raise ValueError('unknown fold or model')
    fm = load(folds_file)
    if digest(path_file) != fm['provenance']['paths_sha256']:
        raise ValueError('fold manifest does not match trajectory file')
    spec = fm['folds'][fold]
    c = spec['cohorts'][model]
    lower, upper = BOUNDS[model]
    if (c['min_dmax_angstrom'], c['max_dmax_exclusive_angstrom']) != (lower, upper):
        raise ValueError('cohort bounds differ from the model definition')
    by_id = {r['path_id']: (r, t) for r, t in paths}
    outer = set(spec['outer_evaluation'])
    hist = set(fm['historical_test'])
    dev = set().union(*(fm['folds'][f]['outer_evaluation'] for f in FOLDS))
    train = c['train']
    if len(set(train)) != len(train) or not set(train) <= dev - outer or set(train) & hist:
        raise ValueError('training membership overlaps outer fold or historical test')
    for pid in train:
        d = metrics(by_id[pid][0])['endpoint_dmax']
        if not in_bounds(d, lower, upper):
            raise ValueError(f'out-of-cohort training path {pid}: dmax {d}')
    # Completeness: every in-bound path of the training folds is included.
    missing = [p for p in dev - outer - set(train)
               if in_bounds(metrics(by_id[p][0])['endpoint_dmax'], lower, upper)]
    if missing:
        raise ValueError('cohort omits in-bound training paths: '+', '.join(sorted(missing)[:5]))
    return [by_id[p] for p in train], [by_id[p] for p in spec['outer_evaluation']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folds', type=Path, default=Path('trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json'))
    p.add_argument('--paths', type=Path, default=Path('data/generated/stage1/smidt_full/trajectories.json'))
    p.add_argument('--split', type=Path, default=Path('data/generated/stage1/cohorts/splits.json'))
    p.add_argument('--manifest', type=Path, default=Path('data/raw/manifest.json'))
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    report = verify(a.folds, a.paths, a.split, a.manifest)
    text = json.dumps(report, indent=2, allow_nan=False)
    if a.out:
        if a.out.exists():
            raise SystemExit('output exists')
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text+'\n', encoding='utf-8')
    print(text)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
