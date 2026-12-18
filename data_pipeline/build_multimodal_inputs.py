"""Phase A/B inputs for Stage 1 multimodal CFM (no fitting): eligibility, frozen grouped
folds, family representatives, M0 references, oracle mode descriptors and audits.

Reads only the frozen parent database v1, the historical Smidt grouped 3-fold
manifest and the raw alias manifest. Zhang & Zhu records are not read.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from data_pipeline.audit_source_overlap import alias_index, aliases, canonical_formula
from data_pipeline import parent_verifier as pv
from models.stage1.mode_descriptor import GLOBAL_NAMES, SITE_NAMES, descriptor

SCHEMA = 'stage1_multimodal_inputs/v1'
PRIORITY = {'smidt_reference': 0, 'ricci_relaxed_reference': 0, 'ricci_unrelaxed_candidate': 1,
            'bcs_generated_candidate': 2}
FOLDS = ('fold_1', 'fold_2', 'fold_3')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rep_key(p):
    """Deterministic representative order: source priority, then immutable source-record id."""
    return (PRIORITY[p['category']], p['parent_id'])


def write(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, separators=(',', ':')) if compact else json.dumps(obj, indent=1)
    path.write_text(text + '\n', encoding='utf-8', newline='\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db', type=Path, default=Path('stage1_multimodal_results/parent_database/v1_2026-12-13'))
    ap.add_argument('--folds', type=Path, default=Path('trajectory_audit_results/grouped_3fold/grouped_3fold_splits.json'))
    ap.add_argument('--manifest', type=Path, default=Path('data/raw/manifest.json'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        ap.error('output directory is not empty')
    from pymatgen.core import Lattice, Structure
    parents = json.loads((a.db / 'parent_index.json').read_text(encoding='utf-8'))['parents']
    polar_index = {p['polar_condition_id']: p for p in
                   json.loads((a.db / 'polar_index.json').read_text(encoding='utf-8'))['polar_conditions']}
    ledger = json.loads((a.db / 'verification_ledger.json').read_text(encoding='utf-8'))['records']
    old = json.loads(a.folds.read_text(encoding='utf-8'))
    raw_manifest = json.loads(a.manifest.read_text(encoding='utf-8-sig'))
    lookup, _ = alias_index(raw_manifest)

    # ---------------------------------------------------------------- eligibility
    exclusions, eligible = [], []
    for p in parents:
        if p['status'] != 'verified':
            continue
        reasons = []
        if not p['geometry'].get('geometry_valid'):
            reasons.append('geometry_safeguard_failed')
        if p['exceeds_model_strain_cap']:
            reasons.append('exceeds_model_strain_cap')
        if reasons:
            exclusions.append(dict(parent_id=p['parent_id'], polar_condition_id=p['polar_condition_id'],
                                   category=p['category'], family_id=p['family_id'], stage='eligibility',
                                   reasons=reasons))
        else:
            eligible.append(p)
    counts_pre = dict(verified=sum(p['status'] == 'verified' for p in parents), eligible=len(eligible),
                      conditions=len({p['polar_condition_id'] for p in eligible}),
                      families=len({p['family_id'] for p in eligible}),
                      variants=len({p['variant_id'] for p in eligible}))
    fam_by_cond = defaultdict(set)
    for p in eligible:
        fam_by_cond[p['polar_condition_id']].add(p['family_id'])
    counts_pre['multi_family_conditions'] = sum(len(v) > 1 for v in fam_by_cond.values())

    # ---------------------------------------------------------------- groups (all conditions, all sources)
    cond_ids = sorted(polar_index)
    smidt_paths = defaultdict(set)
    for r in ledger:
        if r.get('category') == 'smidt_reference':
            smidt_paths[r['polar_condition_id']].add(r['source_refs']['path_id'])
    parent_uf = {c: c for c in cond_ids}

    def root(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x
    seen = {}
    for c in cond_ids:
        p = polar_index[c]
        keys = [('formula', canonical_formula(p['formula'])), ('mpid', p['mpid'])]
        keys += [('id', v) for v in aliases(p['mpid'], lookup)]
        for k in keys:
            if k in seen:
                parent_uf[root(c)] = root(seen[k])
            else:
                seen[k] = c
    groups = defaultdict(list)
    for c in cond_ids:
        groups[root(c)].append(c)
    group_of = {c: min(groups[root(c)]) for c in cond_ids}
    members = {min(v): sorted(v) for v in groups.values()}

    # historical fold assignment of Smidt paths
    old_fold = {}
    for f in FOLDS:
        for pid in old['folds'][f]['outer_evaluation']:
            old_fold[pid] = f
    hist = set(old['historical_test'])
    conflicts, group_fold, group_hist = [], {}, {}
    for g, cs in members.items():
        folds = {old_fold[pid] for c in cs for pid in smidt_paths.get(c, ()) if pid in old_fold}
        h = any(pid in hist for c in cs for pid in smidt_paths.get(c, ()))
        group_hist[g] = h
        if len(folds) > 1:
            conflicts.append(dict(group=g, issue='smidt_paths_from_different_historical_folds', folds=sorted(folds)))
        if h and folds:
            conflicts.append(dict(group=g, issue='historical_test_and_development_paths_in_one_group',
                                  folds=sorted(folds)))
        if folds:
            group_fold[g] = sorted(folds)[0]
    # leakage exclusions: every condition grouped with a historical-test Smidt path
    hist_excluded = {c for g, cs in members.items() if group_hist[g] for c in cs}
    for p in eligible:
        if p['polar_condition_id'] in hist_excluded:
            exclusions.append(dict(parent_id=p['parent_id'], polar_condition_id=p['polar_condition_id'],
                                   category=p['category'], family_id=p['family_id'], stage='leakage',
                                   reasons=['grouped_with_historical_smidt_test']))
    eligible = [p for p in eligible if p['polar_condition_id'] not in hist_excluded]

    # ---------------------------------------------------------------- representatives, M0
    by_family = defaultdict(list)
    for p in eligible:
        by_family[p['family_id']].append(p)
    reps = {f: min(ps, key=rep_key) for f, ps in by_family.items()}
    for f, ps in by_family.items():
        for p in ps:
            if p['parent_id'] != reps[f]['parent_id']:
                exclusions.append(dict(parent_id=p['parent_id'], polar_condition_id=p['polar_condition_id'],
                                       category=p['category'], family_id=f, stage='representative',
                                       reasons=['not_family_representative_in_initial_experiment']))
    cond_fams = defaultdict(list)
    for f, p in reps.items():
        cond_fams[p['polar_condition_id']].append(p)
    for c in cond_fams:
        cond_fams[c].sort(key=lambda p: (rep_key(p), p['family_id']))   # order = M0 priority; index 0 = M0

    # ---------------------------------------------------------------- fold assignment of new groups
    def gstats(g):
        cs = [c for c in members[g] if c in cond_fams]
        fam = [p for c in cs for p in cond_fams[c]]
        cat = Counter(p['category'] for p in fam)
        return np.array([len(cs), sum(len(cond_fams[c]) == 1 for c in cs), sum(len(cond_fams[c]) > 1 for c in cs),
                         len(fam)] + [cat[k] for k in PRIORITY], float)
    active = [g for g in members if any(c in cond_fams for c in members[g])]
    total = sum(gstats(g) for g in active)
    target = total / 3
    load = {f: np.zeros_like(total) for f in FOLDS}
    for g in active:
        if g in group_fold:
            load[group_fold[g]] += gstats(g)
    new = sorted((g for g in active if g not in group_fold), key=lambda g: (-gstats(g)[3], g))
    scale = np.where(target > 0, target, 1)
    for g in new:
        s = gstats(g)
        best = min(FOLDS, key=lambda f: (sum(((load[k] + (s if k == f else 0)) - target) ** 2 / scale ** 2
                                             for k in FOLDS).sum(), f))
        group_fold[g] = best
        load[best] += s
    fold_of = {c: group_fold[group_of[c]] for c in cond_fams}

    # ---------------------------------------------------------------- overlap verification
    def overlap(fold):
        out_c = [c for c in cond_fams if fold_of[c] == fold]
        tr_c = [c for c in cond_fams if fold_of[c] != fold]
        res = {}
        for name, fn in (('reduced_composition', lambda c: {canonical_formula(polar_index[c]['formula'])}),
                         ('material_id', lambda c: {polar_index[c]['mpid']}),
                         ('known_alias', lambda c: set(aliases(polar_index[c]['mpid'], lookup)))):
            a_, b_ = set().union(*[fn(c) for c in out_c]), set().union(*[fn(c) for c in tr_c])
            res[name] = len(a_ & b_)
        return res
    transitions = {}
    for f in FOLDS:
        tr = {(p['polar_sg'], p['parent_sg']) for c in cond_fams if fold_of[c] != f for p in cond_fams[c]}
        outer = [(p['polar_sg'], p['parent_sg']) for c in cond_fams if fold_of[c] == f for p in cond_fams[c]]
        transitions[f] = dict(outer_families=len(outer), outer_transitions=len(set(outer)),
                              outer_families_with_seen_transition=sum(t in tr for t in outer),
                              outer_transitions_unseen=sorted([list(t) for t in set(outer) - tr]))

    # ---------------------------------------------------------------- descriptors + model data
    aligned_cache, conditions, desc_rows = {}, [], []
    for c in sorted(cond_fams):
        fn = a.db / polar_index[c]['aligned_pairs_file']
        if fn not in aligned_cache:
            aligned_cache.clear()
            aligned_cache[fn] = {t['path_id']: t for t in json.loads(fn.read_text(encoding='utf-8'))['trajectories']}
        traj = aligned_cache[fn]
        first = traj[cond_fams[c][0]['parent_id']]
        z = first['z']
        from pymatgen.core import Element
        species = [Element.from_Z(k).symbol for k in z]
        frac0, lat0 = np.asarray(first['frac'][0]), np.asarray(first['lattice'][0])
        polar = Structure(Lattice(lat0), species, frac0)
        g_ops = pv.cell_operations(polar, pv.PRIMARY)
        fams = []
        for k, p in enumerate(cond_fams[c]):
            t = traj[p['parent_id']]
            # oracle embedding H from the representative parent; only H enters the descriptor
            centered = Structure(Lattice(np.asarray(t['lattice'][1])), species,
                                 frac0 + np.asarray(t['centered_u_frac']))
            h_ops = pv.cell_operations(centered, pv.PRIMARY)
            d = descriptor(species, frac0, lat0, g_ops, h_ops, p['polar_sg'], p['parent_sg'])
            fams.append(dict(family_id=p['family_id'], parent_id=p['parent_id'], category=p['category'],
                             variant_id=p['variant_id'], parent_sg=p['parent_sg'],
                             u=t['centered_u_frac'], e=t['log_strain'],
                             mode=dict(global_=d['global_'], site=d['site']), descriptor_key=list(map(str, d['key']))))
            desc_rows.append(dict(polar_condition_id=c, family_id=p['family_id'], fold=fold_of[c],
                                  polar_sg=p['polar_sg'], parent_sg=p['parent_sg'], category=p['category'],
                                  key=d['key'], tkey=d['transferable_key'], flags=d['flags'], audit=d['audit']))
        conditions.append(dict(polar_condition_id=c, mpid=polar_index[c]['mpid'], formula=polar_index[c]['formula'],
                               fold=fold_of[c], group=group_of[c], z=z, polar=frac0.tolist(), lattice=lat0.tolist(),
                               m0_index=0, families=fams))
        print(c, len(fams), flush=True)

    # ---------------------------------------------------------------- descriptor audit
    key_str = lambda r: json.dumps(r['key'])
    by_key = defaultdict(list)
    for r in desc_rows:
        by_key[key_str(r)].append(r)
    within = []
    by_c = defaultdict(list)
    for r in desc_rows:
        by_c[r['polar_condition_id']].append(r)
    same_transition = []
    for c, rs in by_c.items():
        ks = Counter(key_str(r) for r in rs)
        if any(v > 1 for v in ks.values()):
            within.append(dict(polar_condition_id=c, families=[r['family_id'] for r in rs if ks[key_str(r)] > 1]))
        tc = Counter(r['parent_sg'] for r in rs)
        for sg, n in tc.items():
            if n > 1:
                sub = [r for r in rs if r['parent_sg'] == sg]
                same_transition.append(dict(polar_condition_id=c, parent_sg=sg, families=[r['family_id'] for r in sub],
                                            distinct_descriptors=len({key_str(r) for r in sub})))
    coverage = {}
    for f in FOLDS:
        outer = [r for r in desc_rows if r['fold'] == f]
        coverage[f] = dict(outer_families=len(outer))
        for name, fn in (('exact', key_str), ('transferable', lambda r: json.dumps(r['tkey'])),
                         ('transition', lambda r: json.dumps([r['polar_sg'], r['parent_sg']]))):
            tr_keys = Counter(fn(r) for r in desc_rows if r['fold'] != f)
            coverage[f][name] = dict(outer_unseen=sum(tr_keys[fn(r)] == 0 for r in outer),
                                     outer_rare_lt3=sum(0 < tr_keys[fn(r)] < 3 for r in outer),
                                     train_distinct=len(tr_keys))
    audit = dict(schema=SCHEMA, global_feature_names=GLOBAL_NAMES, site_feature_names=SITE_NAMES,
                 inputs_used='polar input (species, fractional coordinates, lattice) + oracle parent operation set H',
                 not_used='reference atomic correspondence, displacement, strain, geometry, symmetrized coordinates',
                 families=len(desc_rows), distinct_descriptors=len(by_key),
                 distinct_transferable_descriptors=len({json.dumps(r['tkey']) for r in desc_rows}),
                 collisions_across_families=sum(len(v) > 1 for v in by_key.values()),
                 collisions_within_condition=within, same_transition_distinct_families=same_transition,
                 flags=dict(Counter(fl for r in desc_rows for fl in r['flags'])),
                 flagged_families=[dict(family_id=r['family_id'], flags=r['flags']) for r in desc_rows if r['flags']],
                 coverage_by_fold=coverage,
                 parent_sg_counts=dict(Counter(r['parent_sg'] for r in desc_rows).most_common()),
                 rows=[dict(r, key=list(map(str, r['key'])), tkey=list(map(str, r['tkey']))) for r in desc_rows])

    # ---------------------------------------------------------------- write
    out = a.out
    fold_summary = {}
    for f in FOLDS:
        cs = [c for c in conditions if c['fold'] == f]
        fold_summary[f] = dict(conditions=len(cs), single_family=sum(len(c['families']) == 1 for c in cs),
                               multi_family=sum(len(c['families']) > 1 for c in cs),
                               families=sum(len(c['families']) for c in cs),
                               by_category=dict(Counter(x['category'] for c in cs for x in c['families'])),
                               groups=len({c['group'] for c in cs}), overlap_with_other_folds=overlap(f))
    manifest = dict(
        schema=SCHEMA,
        inputs=dict(parent_database=a.db.as_posix(),
                    parent_database_sha256sums=sha(a.db / 'SHA256SUMS.txt'),
                    historical_folds=a.folds.as_posix(), historical_folds_sha256=sha(a.folds),
                    alias_manifest=a.manifest.as_posix(), alias_manifest_sha256=sha(a.manifest),
                    zhang_zhu='not read'),
        rules=dict(eligibility='verified + geometry_valid + not exceeding model strain cap',
                   grouping='union of reduced composition (canonical formula), material id and known aliases over '
                            'all conditions of all sources',
                   historical_test='every condition grouped with a historical Smidt test path is excluded',
                   smidt_folds='historical grouped 3-fold assignment preserved (outer_evaluation membership)',
                   new_groups='greedy, largest first, minimizing squared normalized deviation of per-fold '
                              '[conditions, single, multi, families, per-category families] from total/3; '
                              'ties by fold name',
                   representative='one per family: source priority (Smidt / Ricci relaxed 0, Ricci unrelaxed 1, '
                                  'BCS 2), tie-break by immutable source-record id (parent_id)',
                   m0_reference='family whose representative sorts first by the same rule (families[0]); '
                                'local family ids are not used'),
        counts_before_leakage=counts_pre,
        counts_final=dict(conditions=len(conditions), families=sum(len(c['families']) for c in conditions),
                          multi_family_conditions=sum(len(c['families']) > 1 for c in conditions)),
        historical_conflicts=conflicts,
        historical_test_excluded_conditions=sorted(hist_excluded),
        folds=fold_summary, transition_support=transitions,
        conditions={c['polar_condition_id']: dict(fold=c['fold'], group=c['group'],
                                                   families=[dict(family_id=x['family_id'], representative=x['parent_id'],
                                                                  category=x['category']) for x in c['families']],
                                                   m0_reference=c['families'][0]['parent_id'])
                    for c in conditions})
    write(out / 'eligibility_split_manifest.json', manifest)
    write(out / 'exclusion_ledger.json', dict(schema=SCHEMA, note='DB held/rejected records remain in the parent '
                                              'database verification_ledger.json', records=exclusions))
    write(out / 'mode_descriptor_audit.json', audit)
    write(out / 'conditions.json', dict(schema=SCHEMA, conditions=conditions), compact=True)
    (out / '.gitattributes').write_text('* -text\n', encoding='utf-8', newline='\n')
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files),
                                        encoding='utf-8', newline='\n')
    print(json.dumps(dict(counts_pre=counts_pre, final=manifest['counts_final'], conflicts=len(conflicts),
                          hist_excluded=len(hist_excluded), folds=fold_summary, transitions={
                              f: {k: v for k, v in t.items() if k != 'outer_transitions_unseen'}
                              for f, t in transitions.items()},
                          descriptor=dict(distinct=audit['distinct_descriptors'],
                                          collisions=audit['collisions_across_families'],
                                          within=len(within), flags=audit['flags'], coverage=coverage)), indent=1))


if __name__ == '__main__':
    main()
