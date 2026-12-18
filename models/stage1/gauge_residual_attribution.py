"""Attribution of residual gauge-identity failures after the strain-frame correction (diagnostic; changes nothing).

For every family of the frozen multimodal conditions, and every polar gauge g = (W, w),
the gauge image of the reference (u, E) should equal the reference (g is a parent
symmetry).  The residual ||E' - E|| of parent_verifier.apply_gauge (R_c = c^-1 W^T c, Cholesky frame;
E' = 1/2 log(R_c^-1 exp(2E) R_c^-T)) is decomposed with frame-free quantities in the
polar fractional basis:

  polar_metric     ||W^T G0 W - G0|| / ||G0||   G0 = L0 L0^T  (polar input only approximately g-symmetric)
  parent_metric    ||W^T G1 W - G1|| / ||G1||   G1 = parent metric in the polar basis
  rot_orthogonality ||R_c R_c^T - I||            (nonzero iff polar_metric != 0)
  frame_free       ||E_img - E||, E_img the log strain of the relabelled parent metric W^-T G1 W^-1:
                   the residual a perfect implementation must give (parent not exactly g-symmetric)
  consistency      ||E_img - R_c^T E R_c||: deformation-space action vs reconstructed crystal geometry
  conjugation      residual of the orthogonal-conjugation form R_c^T E R_c (exact only if polar_metric = 0)
  orthogonalized   conjugation residual with R_c replaced by its nearest orthogonal matrix

Arrays are reconstructed from the original source structures in float64 with
parent_verifier.verify_pair (no float32 cast) and compared with the stored arrays.
Symmetry of the reconstructed parent and of the polar input is re-measured at
tighter symprec (spglib) to separate approximate symmetry from implementation error.
"""
import argparse
import csv
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.linalg import logm, polar

from data_pipeline import parent_verifier as pv
from data_pipeline.build_parent_database import read_structure
from models.stage1.validation import symmetry_info

TIGHT = (1e-3, 1e-4, 1e-5)


def log_strain_from_metric(chol, g1):
    m = np.linalg.solve(chol, np.linalg.solve(chol, g1).T).T          # c^-1 G1 c^-T
    return np.real(logm((m + m.T) / 2)) / 2


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def gauge_rows(u, e, frac0, L0, L1, gauges):
    chol = np.linalg.cholesky(L0 @ L0.T)
    g0, g1 = L0 @ L0.T, L1 @ L1.T
    rows = []
    for k, (perm, w, r) in enumerate(gauges):
        gu, ge = pv.apply_gauge(u, e, perm, w, r)
        winv = np.linalg.inv(w)
        e_img = log_strain_from_metric(chol, winv.T @ g1 @ winv)
        ro = polar(r)[0]
        rows.append(dict(gauge=k, residual=float(np.linalg.norm(ge - e)),
                         coordinate_residual_angstrom=float(np.linalg.norm(pv._wrap(gu - u) @ L0, axis=1).max()),
                         polar_metric=rel(w.T @ g0 @ w, g0), parent_metric=rel(w.T @ g1 @ w, g1),
                         rot_orthogonality=float(np.linalg.norm(r @ r.T - np.eye(3))),
                         frame_free=float(np.linalg.norm(e_img - e)),
                         consistency=float(np.linalg.norm(e_img - ge)),
                         conjugation=float(np.linalg.norm(r.T @ e @ r - e)),
                         orthogonalized=float(np.linalg.norm(ro.T @ e @ ro - e)),
                         cholesky_vs_lab_conjugate=float(np.linalg.norm(
                             r - (lambda q: q @ (np.linalg.inv(L0) @ w.T @ L0) @ q.T)(np.linalg.solve(chol, L0))))))
    return rows


def attribute(w, tol):
    if w['residual'] <= tol:
        return 'pass'
    if w['consistency'] > tol:
        return 'unresolved: deformation action inconsistent with crystal geometry'
    if w['frame_free'] > tol:
        return 'parent lattice not exactly g-symmetric (approximate symmetry within symprec)'
    return 'unresolved'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--inputs', type=Path, required=True, help='multimodal conditions.json (frozen)')
    ap.add_argument('--database', type=Path, required=True, help='parent database version folder (read only)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tol', type=float, default=1e-4)
    ap.add_argument('--recompute', choices=('failing', 'all'), default='all')
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    if a.out.exists() and any(a.out.iterdir()):
        ap.error('output directory is not empty')
    from pymatgen.core import Element, Structure, Lattice
    from models.stage1.crystal_validity import to_structure
    parents = {p['parent_id']: p for p in json.loads((a.database / 'parent_index.json').read_text(encoding='utf-8'))['parents']}
    fam_rows, gauge_out = [], []
    for c in json.loads(a.inputs.read_text(encoding='utf-8'))['conditions']:
        L0 = np.asarray(c['lattice'], float)
        frac0 = np.asarray(c['polar'], float)
        species = [Element.from_Z(int(z)).symbol for z in c['z']]
        ps = to_structure(c['z'], frac0, L0)
        gauges = pv.polar_permutations(pv.cell_operations(ps, pv.PRIMARY), species, frac0, L0)
        q = np.linalg.solve(np.linalg.cholesky(L0 @ L0.T), L0)
        for f in c['families']:
            u, e = np.asarray(f['u'], float), np.asarray(f['e'], float)
            L1 = pv.lattice_from_strain(L0, e)
            rows = gauge_rows(u, e, frac0, L0, L1, gauges)
            worst = max(rows, key=lambda r: r['residual'], default=None)
            row = dict(condition=c['polar_condition_id'], family=f['family_id'], parent_id=f['parent_id'],
                       category=f['category'], parent_sg=f['parent_sg'], gauges=len(gauges),
                       lattice_is_cholesky_oriented=bool(np.allclose(q, np.eye(3), atol=1e-8)),
                       strain_norm=float(np.linalg.norm(e)),
                       n_gauges_failing=sum(r['residual'] > a.tol for r in rows))
            row.update({f'worst_{k}': v for k, v in (worst or {}).items()})
            fail = worst is not None and worst['residual'] > a.tol
            if a.recompute == 'all' or fail:
                p = parents[f['parent_id']]
                pol = read_structure(a.database / 'structures' / 'polar' / f"{c['polar_condition_id'].replace('@', '_')}.json")
                par = read_structure(a.database / p['source_structure_file'])
                try:
                    arr = pv.verify_pair(pol, par, {}, source_correspondence=f['category'] == 'smidt_reference')
                    fu, fe, flat = np.asarray(arr['u']), np.asarray(arr['e']), np.asarray(arr['lattice'])
                    fr = gauge_rows(fu, fe, np.asarray(arr['frac'][0]), flat[0], flat[1], gauges)
                    fw = fr[worst['gauge']] if worst else None
                    row.update(recomputed_status='verified',
                               recomputed_u_max_abs_diff=float(np.abs(fu - u).max()),
                               recomputed_e_max_abs_diff=float(np.abs(fe - e).max()),
                               recomputed_polar_lattice_max_abs_diff=float(np.abs(flat[0] - L0).max()),
                               recomputed_worst_residual=max((r['residual'] for r in fr), default=0.),
                               recomputed_same_gauge_residual=fw['residual'] if fw else 0.,
                               recomputed_same_gauge_frame_free=fw['frame_free'] if fw else 0.)
                except pv.PairFailure as exc:
                    row.update(recomputed_status=f'failed: {exc}')
                if fail:
                    rec_par = Structure(Lattice(L1), species, frac0 + u)
                    for s in TIGHT:
                        for name, st in (('parent', rec_par), ('polar', ps)):
                            try:
                                row[f'{name}_sg_symprec_{s:g}'] = symmetry_info(st, s)['space_group']
                            except Exception as exc:
                                row[f'{name}_sg_symprec_{s:g}'] = f'error: {type(exc).__name__}'
                    row['polar_sg_symprec_0.01'] = symmetry_info(ps, pv.PRIMARY)['space_group']
                    for r in rows:
                        if r['residual'] > a.tol:
                            gauge_out.append(dict(condition=c['polar_condition_id'], family=f['family_id'],
                                                  category=f['category'], **r, attribution=attribute(r, a.tol)))
            row['attribution'] = attribute(worst, a.tol) if worst else 'pass'
            fam_rows.append(row)
    a.out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in fam_rows for k in r))
    for name, rows, fields in (('family_residuals.csv', fam_rows, keys),
                               ('failing_gauges.csv', gauge_out, list(gauge_out[0]) if gauge_out else ['none'])):
        with (a.out / name).open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=fields, lineterminator='\n', restval='')
            w.writeheader()
            w.writerows(rows)
    bad = [r for r in fam_rows if r['attribution'] != 'pass']
    rec = [r for r in fam_rows if r.get('recomputed_status') == 'verified']
    summ = dict(
        tolerance=a.tol, families=len(fam_rows), conditions=len({r['condition'] for r in fam_rows}),
        families_failing=len(bad), conditions_failing=len({r['condition'] for r in bad}),
        failing_by_category={k: sum(r['category'] == k for r in bad) for k in sorted({r['category'] for r in fam_rows})},
        attribution={k: sum(r['attribution'] == k for r in bad) for k in sorted({r['attribution'] for r in bad})},
        max_residual=max(r.get('worst_residual', 0.) for r in fam_rows),
        max_consistency=max(r.get('worst_consistency', 0.) for r in fam_rows),
        max_rot_orthogonality=max(r.get('worst_rot_orthogonality', 0.) for r in fam_rows),
        max_coordinate_residual_angstrom=max(r.get('worst_coordinate_residual_angstrom', 0.) for r in fam_rows),
        recomputed_from_sources=len(rec),
        recomputed_failed=sum(str(r.get('recomputed_status', '')).startswith('failed') for r in fam_rows),
        recomputed_max_e_diff=max((r['recomputed_e_max_abs_diff'] for r in rec), default=None),
        recomputed_max_u_diff=max((r['recomputed_u_max_abs_diff'] for r in rec), default=None),
        recomputed_failing=sum(r['recomputed_worst_residual'] > a.tol for r in rec),
        families_failing_secondary_tolerance_2e_3=sum(r.get('worst_residual', 0.) > 2e-3 for r in fam_rows))
    (a.out / 'summary.json').write_text(json.dumps(dict(note=__doc__, summary=summ), indent=1) + '\n',
                                        encoding='utf-8', newline='\n')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
