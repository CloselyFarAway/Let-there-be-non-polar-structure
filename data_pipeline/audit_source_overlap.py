"""Conservative metadata overlap screen before Smidt/Ricci model comparison."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

MPID = re.compile(r'^(?:mp|mvc)-\d+$')


def load_json(path):
    raw = path.read_bytes()
    rows = json.loads(raw.decode('utf-8-sig'))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f'Expected a list of records: {path}')
    return rows, hashlib.sha256(raw).hexdigest()


def canonical_formula(value):
    from pymatgen.core import Composition
    c = Composition(value).element_composition
    amounts = c.get_el_amt_dict()
    if not amounts or any(v <= 0 for v in amounts.values()):
        raise ValueError('invalid composition')
    total = sum(amounts.values())
    # Atomic fractions, independent of ordering, cell multiplicity and parentheses.
    return tuple(sorted((e, round(v / total, 12)) for e, v in amounts.items()))


def spacegroup_number(value):
    import gemmi
    if isinstance(value, dict):
        value = value.get('value')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if 1 <= value <= 230 and int(value) == value:
            return int(value)
        raise ValueError('invalid space group number')
    if isinstance(value, str):
        value = value.strip().replace('_', '').replace('−', '-')
        if value.isdecimal():
            return spacegroup_number(int(value))
        group = gemmi.find_spacegroup_by_name(value)
        if group is not None:
            return group.number
    raise ValueError(f'unrecognized space group: {value!r}')


def valid_id(value):
    return value if isinstance(value, str) and MPID.fullmatch(value) else None


def normalize(raw, project):
    if raw.get('project') != project or not raw.get('id'):
        raise ValueError(f'Wrong project or missing contribution ID: {raw.get("id")}')
    d = raw.get('data', {})
    if project == 'ferroelectrics':
        p = d.get('polar', {})
        n = d.get('nonpolar', {})
        pid, nid, sg = p.get('mpid'), n.get('mpid'), p.get('spacegroup')
    else:
        pid, nid, sg = raw.get('identifier'), None, d.get('Polar', {}).get('spacegroup')
    errors = []
    formula = raw.get('formula')
    try:
        key = canonical_formula(formula)
    except Exception as exc:
        key = None
        errors.append('formula: ' + str(exc))
    try:
        sgnum = spacegroup_number(sg)
    except Exception as exc:
        sgnum = None
        errors.append('polar_spacegroup: ' + str(exc))
    if not valid_id(pid):
        errors.append('missing_or_invalid_polar_id')
    if project == 'ferroelectrics' and not valid_id(nid):
        errors.append('missing_or_invalid_parent_id')
    return dict(contribution_id=raw['id'], identifier=raw.get('identifier'),
                polar_id=valid_id(pid), parent_id=valid_id(nid), formula=formula,
                formula_key=key, polar_sg=sgnum, polar_sg_raw=sg,
                quality=d.get('workflow', {}).get('category'),
                workflow_status=d.get('workflow', {}).get('status'),
                information=d.get('Information'),
                polarization=d.get('Polarization', {}).get('value'),
                metadata_errors=errors)


def alias_index(manifest):
    """Tentative alias connected components, not established structure identities."""
    graph = defaultdict(set)
    ledger = []
    for r in manifest:
        if r.get('source') not in ('smidt', 'ricci'):
            continue
        for role, current_key, history_key in (
                ('polar', 'polar_mpid', 'historical_polar_ids'),
                ('parent', 'parent_id', 'historical_parent_ids')):
            current = valid_id(r.get(current_key))
            if not current:
                continue
            for old in r.get(history_key, []):
                old = valid_id(old)
                if old and old != current:
                    graph[current].add(old)
                    graph[old].add(current)
                    ledger.append(dict(old=old, current=current, role=role,
                                       source=r['source'], seed_id=r.get('seed_id')))
    lookup = {}
    for start in sorted(graph):
        if start in lookup:
            continue
        seen, pending = set(), [start]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(graph[node] - seen)
        component = frozenset(seen)
        for node in seen:
            lookup[node] = component
    return lookup, ledger


def aliases(ident, lookup):
    if ident is None:
        return frozenset()
    return lookup.get(ident, frozenset([ident]))


def distinct(rows, project):
    seen = {}
    for raw in rows:
        cid = raw.get('id')
        if cid in seen:
            if raw != seen[cid]:
                raise ValueError(f'Conflicting duplicate contribution {cid}')
            continue
        seen[cid] = raw
    return [normalize(r, project) for r in seen.values()]


def compare(smidt_raw, ricci_raw, manifest):
    smidt = distinct(smidt_raw, 'ferroelectrics')
    ricci = distinct(ricci_raw, 'ferroelectrics_ext')
    lookup, ledger = alias_index(manifest)
    results = []
    for r in ricci:
        rid = r['polar_id']
        r_alias = aliases(rid, lookup)
        matches = []
        for s in smidt:
            reasons = []
            common_polar = r_alias & aliases(s['polar_id'], lookup)
            common_parent = r_alias & aliases(s['parent_id'], lookup)
            if rid is not None and rid == s['polar_id']:
                reasons.append('exact_polar_id')
            elif common_polar:
                reasons.append('historical_or_updated_polar_alias')
            if rid is not None and rid == s['parent_id']:
                reasons.append('exact_smidt_parent_id')
            elif common_parent:
                reasons.append('historical_or_updated_parent_alias')
            if r['formula_key'] is not None and r['formula_key'] == s['formula_key']:
                reasons.append('same_reduced_composition')
                if r['polar_sg'] is not None and r['polar_sg'] == s['polar_sg']:
                    reasons.append('same_composition_and_polar_sg')
            if reasons:
                matches.append(dict(smidt_contribution_id=s['contribution_id'],
                                    workflow_id=s['identifier'], polar_id=s['polar_id'],
                                    parent_id=s['parent_id'], formula=s['formula'],
                                    polar_sg=s['polar_sg'], quality=s['quality'],
                                    workflow_status=s['workflow_status'],
                                    reasons=reasons, common_polar_aliases=sorted(common_polar),
                                    common_parent_aliases=sorted(common_parent)))
        reasons = sorted({reason for m in matches for reason in m['reasons']})
        if any(x in reasons for x in ('exact_polar_id', 'historical_or_updated_polar_alias',
                                      'exact_smidt_parent_id', 'historical_or_updated_parent_alias')):
            status = 'hold_id_overlap'
        elif 'same_composition_and_polar_sg' in reasons:
            status = 'hold_composition_and_sg'
        elif 'same_reduced_composition' in reasons:
            status = 'hold_composition_only'
        elif r['metadata_errors']:
            status = 'hold_metadata_error'
        else:
            status = 'metadata_screen_clear'
        results.append(dict(**r, status=status, reasons=reasons, matches=matches))
    summary = dict(smidt_records=len(smidt), ricci_records=len(ricci),
                   smidt_polar_ids=len({r['polar_id'] for r in smidt if r['polar_id']}),
                   ricci_polar_ids=len({r['polar_id'] for r in ricci if r['polar_id']}),
                   status_counts=dict(Counter(r['status'] for r in results)),
                   reason_counts=dict(Counter(x for r in results for x in r['reasons'])),
                   smidt_metadata_errors=sum(bool(r['metadata_errors']) for r in smidt),
                   ricci_metadata_errors=sum(bool(r['metadata_errors']) for r in ricci),
                   alias_edges=len(ledger))
    return dict(summary=summary, alias_ledger=ledger,
                smidt_metadata_errors=[r for r in smidt if r['metadata_errors']],
                ricci_records=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smidt', type=Path, default=Path('data/source_archives/smidt_mpcontribs_full.json'))
    p.add_argument('--ricci', type=Path, default=Path('data/source_archives/ricci_mpcontribs_full.json'))
    p.add_argument('--manifest', type=Path, default=Path('data/raw/manifest.json'),
                   help='Curated historical/current ID associations; not a structure equivalence proof')
    p.add_argument('--out', type=Path, default=Path('data/generated/audit/source_overlap'))
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error('Output directory is not empty; choose a fresh directory')
    s, sh = load_json(a.smidt)
    r, rh = load_json(a.ricci)
    m, mh = load_json(a.manifest)
    report = compare(s, r, m)
    report['provenance'] = dict(smidt_sha256=sh, ricci_sha256=rh, manifest_sha256=mh,
                               policy='all Smidt records; composition-disjoint metadata screen')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out/'overlap_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    clear = [r['contribution_id'] for r in report['ricci_records']
             if r['status'] == 'metadata_screen_clear']
    (a.out/'metadata_screen_clear.json').write_text(json.dumps(dict(
        provenance=report['provenance'], contribution_ids=clear,
        warning='Not structurally validated or a final independent test set'), indent=2), encoding='utf-8')
    fields = ['contribution_id','polar_id','formula','polar_sg','information','polarization',
              'status','reasons','smidt_workflows','smidt_polar_ids','smidt_parent_ids','metadata_errors']
    with (a.out/'ricci_overlap.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in report['ricci_records']:
            row = {k:r.get(k) for k in fields}
            for key in ('reasons','metadata_errors'):
                row[key] = '; '.join(r[key])
            for key, field in (('smidt_workflows','workflow_id'), ('smidt_polar_ids','polar_id'),
                               ('smidt_parent_ids','parent_id')):
                row[key] = '; '.join(sorted({str(x[field]) for x in r['matches'] if x[field]}))
            writer.writerow(row)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
