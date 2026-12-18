"""Frozen training-only expansion membership for grouped-fold fixed-budget runs.

An expansion (e.g. verified Ricci endpoint pairs) adds training paths to the
Smidt cohort of one fold; it never adds evaluation paths. The membership file
is built and audited separately (overlap/duplicate screening); this module only
re-verifies it at load time and never decides membership itself.

Schema (JSON):
  schema      "stage1_training_expansion/v1"
  provenance  base_paths_sha256, fold_manifest_sha256, extra_paths_sha256
  path_kind   trajectory formulation the expansion is valid for ("linear")
  folds       {fold: {"train": [path_id], "excluded": [{"path_id", "reason"}]}}

Every record of the extra trajectory file must be either trained or excluded
with a reason, separately for each fold.
"""
import hashlib
import json
from pathlib import Path

from data_pipeline.audit_source_overlap import canonical_formula

SCHEMA = 'stage1_training_expansion/v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expansion_cohort(membership_file, fold, path_kind, fold_manifest_file, base_paths_file, base_rows,
                     extra_paths_file, extra_rows):
    """(record, Trajectory) list of expansion training paths for one fold.

    Re-checks hashes, membership accounting, path-ID disjointness from the
    base file, and polar-ID/composition disjointness from this fold's outer
    evaluation and the historical test. Alias-group screening is the job of
    the membership audit; it is not repeated here.
    """
    m = json.loads(Path(membership_file).read_text(encoding='utf-8'))
    if m.get('schema') != SCHEMA:
        raise ValueError('unknown expansion membership schema')
    prov = m['provenance']
    for key, path in (('base_paths_sha256', base_paths_file), ('fold_manifest_sha256', fold_manifest_file),
                      ('extra_paths_sha256', extra_paths_file)):
        if prov.get(key) != digest(path):
            raise ValueError(f'expansion membership {key} does not match')
    if m.get('path_kind') != path_kind:
        raise ValueError('expansion membership is not valid for path kind '+path_kind)
    if fold not in m['folds']:
        raise ValueError('expansion membership has no entry for '+fold)
    spec = m['folds'][fold]
    train = spec['train']
    excluded = {}
    for e in spec['excluded']:
        if not isinstance(e.get('reason'), str) or not e['reason'].strip() or e['path_id'] in excluded:
            raise ValueError('every exclusion needs a unique path ID and a reason')
        excluded[e['path_id']] = e['reason']
    by_id = {r['path_id']: (r, t) for r, t in extra_rows}
    if len(set(train)) != len(train) or set(train) & set(excluded):
        raise ValueError('expansion training membership is duplicated or also excluded')
    if set(train) | set(excluded) != set(by_id):
        raise ValueError('expansion membership does not account for every extra record')
    if not train:
        raise ValueError('empty expansion training membership')
    base = {r['path_id']: r for r, _ in base_rows}
    if set(by_id) & set(base):
        raise ValueError('extra path IDs collide with base path IDs')
    fm = json.loads(Path(fold_manifest_file).read_text(encoding='utf-8'))
    held = set(fm['folds'][fold]['outer_evaluation']) | set(fm['historical_test'])
    held_ids = {base[p]['mpid'] for p in held}
    held_formulas = {canonical_formula(base[p]['formula']) for p in held}
    for pid in train:
        r = by_id[pid][0]
        if r['mpid'] in held_ids or canonical_formula(r['formula']) in held_formulas:
            raise ValueError(f'expansion path {pid} overlaps the outer fold or historical test')
    return [by_id[p] for p in train]
