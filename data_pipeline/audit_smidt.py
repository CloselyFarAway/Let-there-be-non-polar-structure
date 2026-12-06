"""Read-only symmetry and geometry inventory of Smidt current/archived structures.

No network, role assignment, source edits, training eligibility or label transfer.
"""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import math
from pathlib import Path
import re

from models.stage1.validation import ANGLE_TOLERANCE, symmetry_info

DEFAULT_TOLERANCES = (0.0001, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1)
MATCHER_SETTINGS = dict(ltol=0.05, stol=0.1, angle_tol=2,
                        primitive_cell=True, scale=False, attempt_supercell=False)


def expected_space_groups(reported):
    numbers = re.findall(r'No\.?\s*(\d+)', str(reported), re.IGNORECASE)
    return tuple(map(int, numbers)) if len(numbers) == 2 else (None, None)


def contribution_space_groups(contribution):
    metadata = contribution.get('metadata', {})
    def number(role):
        try:
            return int(float(metadata[role]['spacegroup']['value']))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
    return number('polar'), number('nonpolar')


def load_structure(root, relative_path, tolerances):
    from pymatgen.core import Structure
    info = dict(path=relative_path, symmetry={})
    if not relative_path:
        return None, dict(info, error='missing_structure_path')
    try:
        path = root / relative_path
        raw = path.read_bytes()
        info['sha256'] = hashlib.sha256(raw).hexdigest()
        structure = Structure.from_dict(json.loads(raw))
        info.update(formula=structure.composition.reduced_formula,
                    atoms=len(structure), volume_per_atom=structure.volume / len(structure),
                    lattice=structure.lattice.matrix.tolist(), ordered=structure.is_ordered)
    except Exception as exc:
        return None, dict(info, error=f'{type(exc).__name__}: {exc}')
    for tol in tolerances:
        try:
            info['symmetry'][str(tol)] = symmetry_info(structure, tol, ANGLE_TOLERANCE)
        except Exception as exc:
            info['symmetry'][str(tol)] = dict(error=f'{type(exc).__name__}: {exc}')
    info['sg_changes_across_grid'] = len({v['space_group'] for v in info['symmetry'].values()
                                          if 'space_group' in v}) > 1
    info['polarity_changes_across_grid'] = len({v['polar'] for v in info['symmetry'].values()
                                               if 'polar' in v}) > 1
    return structure, info


def compare_geometry(current, archive, matcher):
    """Screen approximate correspondence, never establish endpoint role."""
    if current is None or archive is None:
        return dict(status='missing_structure')
    if current.composition.reduced_composition != archive.composition.reduced_composition:
        return dict(status='composition_mismatch')
    try:
        fit = bool(matcher.fit(current, archive))
        distance = matcher.get_rms_dist(current, archive) if fit else None
        return dict(status='matched_under_screen' if fit else 'not_matched_under_screen',
                    normalized_rmsd=float(distance[0]) if distance is not None else None,
                    normalized_max_displacement=float(distance[1]) if distance is not None else None,
                    volume_per_atom_ratio=(archive.volume / len(archive)) /
                                          (current.volume / len(current)))
    except Exception as exc:
        return dict(status='comparison_error', error=f'{type(exc).__name__}: {exc}')


def audit(root, out, tolerances=DEFAULT_TOLERANCES, mpid=None):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    tolerances = sorted(set(float(x) for x in tolerances))
    if not tolerances or any(not math.isfinite(x) or x <= 0 for x in tolerances):
        raise ValueError('symprec grid must contain finite positive values')
    paths = sorted((root / 'development' / 'smidt').glob('mp-*/seed_*.json'))
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in paths]
    rows = [r for r in rows if mpid is None or r['polar_mpid'] == mpid]
    if not rows:
        raise ValueError('No matching Smidt seeds')
    matcher = StructureMatcher(**MATCHER_SETTINGS)
    cache = {}
    comparisons = {}
    records = []
    csv_rows = []
    counts = {str(t): Counter() for t in tolerances}

    def structure_for(download):
        path = download.get('structure_json') if download else None
        if path not in cache:
            cache[path] = load_structure(root, path, tolerances)
        return cache[path]

    def match(a, b):
        key = (a[1]['path'], b[1]['path'])
        if key not in comparisons:
            comparisons[key] = compare_geometry(a[0], b[0], matcher)
        return comparisons[key]

    for row in rows:
        downloads = row.get('downloads', [])
        p_id, n_id = row['polar_mpid'], row.get('parent_id')
        expected_p, expected_n = expected_space_groups(row.get('reported_space_groups'))
        current = {}
        for name, role, ident in [('polar', 'polar_mp', p_id),
                                  ('parent', 'parent_mp_candidate', n_id)]:
            download = next((d for d in downloads if d['role'] == role and d['id'] == ident), {})
            current[name] = structure_for(download)
        archive = []
        for d in downloads:
            if d['role'] != 'archive_candidate':
                continue
            a = structure_for(d)
            archive.append(dict(structure_id=d['id'], contribution_id=d.get('contribution_id'),
                                download_status=d.get('status'), download_error=d.get('error_type'),
                                role='unresolved', structure=a[1],
                                polar_comparison=match(current['polar'], a),
                                parent_comparison=match(current['parent'], a)))
        pair_sweep = {}
        for t in map(str, tolerances):
            p = current['polar'][1]['symmetry'].get(t, {})
            n = current['parent'][1]['symmetry'].get(t, {})
            classified = 'polar' in p and 'polar' in n
            polarity_ok = p['polar'] and not n['polar'] if classified else None
            sg_agreement = (p['space_group'] == expected_p and n['space_group'] == expected_n
                            if classified and expected_p is not None and expected_n is not None else None)
            pair_sweep[t] = dict(polarity_ok=polarity_ok, reported_sg_agreement=sg_agreement)
            counts[t]['rows'] += 1
            counts[t]['classifiable'] += int(classified)
            counts[t]['polarity_ok'] += int(polarity_ok is True)
            counts[t]['reported_sg_agreement'] += int(sg_agreement is True)
            counts[t]['reported_sg_evaluable'] += int(sg_agreement is not None)
            csv_rows.append(dict(seed_id=row['seed_id'], polar_mpid=p_id, parent_id=n_id,
                                 symprec=t, reported_polar_sg=expected_p, reported_parent_sg=expected_n,
                                 measured_polar_sg=p.get('space_group'), measured_parent_sg=n.get('space_group'),
                                 measured_polar_pg=p.get('point_group'), measured_parent_pg=n.get('point_group'),
                                 polarity_ok=polarity_ok, reported_sg_agreement=sg_agreement))
        histories = {name: row.get(key, []) for name, key in
                     [('polar', 'historical_polar_ids'), ('parent', 'historical_parent_ids')]}
        records.append(dict(seed_id=row['seed_id'], excel_row=row.get('excel_row'),
                            polar_mpid=p_id, parent_id=n_id, historical_ids=histories,
                            historical_alias_present=any(x != ident for name, ident in
                                [('polar', p_id), ('parent', n_id)] for x in histories[name]),
                            reported_space_groups=row.get('reported_space_groups'),
                            expected_sg=dict(polar=expected_p,parent=expected_n),
                            contributions=[dict(id=c['id'], identifier=c.get('identifier'),
                                                expected_sg=contribution_space_groups(c),
                                                structure_ids=c.get('structure_ids', []))
                                           for c in row.get('contributions', [])],
                            current={k:v[1] for k,v in current.items()},
                            current_pair_sweep=pair_sweep, archive_candidates=archive))
        print(row['seed_id'], 'archive candidates:', len(archive), flush=True)

    versions = {}
    for package in ('pymatgen', 'spglib', 'numpy', 'scipy'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    summary = dict(n_seed_rows=len(records),
                   n_polar_ids=len({r['polar_mpid'] for r in records}),
                   n_current_pairs=len({(r['polar_mpid'], r['parent_id']) for r in records}),
                   n_rows_with_historical_alias=sum(r['historical_alias_present'] for r in records),
                   n_rows_without_archive_candidates=sum(not r['archive_candidates'] for r in records),
                   n_unique_structure_paths=sum(p is not None for p in cache),
                   n_structure_load_errors=sum(s is None for p,(s,_) in cache.items() if p is not None),
                   row_level_symmetry_sweep={t:dict(v) for t,v in counts.items()})
    report = dict(summary=summary, tolerances_angstrom=tolerances,
                  angle_tolerance_deg=ANGLE_TOLERANCE, matcher_settings=MATCHER_SETTINGS,
                  matcher_distance_units='normalized by average free length per atom; not Angstrom',
                  versions=versions, records=records)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'symmetry_audit.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    with (out / 'current_symmetry.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/raw'))
    p.add_argument('--out', type=Path, default=Path('data/generated/audit/smidt'))
    p.add_argument('--symprec', type=float, nargs='+', default=DEFAULT_TOLERANCES)
    p.add_argument('--mpid', help='Restrict to one polar MP ID for a smoke test')
    args = p.parse_args()
    audit(args.root, args.out, args.symprec, args.mpid)


if __name__ == '__main__':
    main()
