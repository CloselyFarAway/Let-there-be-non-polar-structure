"""Scope of the parent_verifier.apply_gauge strain-frame inconsistency (audit diagnostic; changes nothing).

Strain E is defined in the Cholesky frame of the polar metric (lattice.deform /
verify_ricci_pairs.strain_from_lattices: L = c Q, deformed = c expm(E) Q), but
apply_gauge rotates E with the Cartesian rotation of the lab frame (rot^T E rot).
For a polar operation g in the parent group, the gauge image of a verified reference
must equal the reference. With Q = c^-1 L the frame-consistent rotation is Q rot Q^T.
This script counts, over all frozen conditions, the families whose gauge-identity
residual exceeds a tolerance with the current and with the frame-consistent rotation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data_pipeline import parent_verifier as pv
from models.stage1.crystal_validity import to_structure
from pymatgen.core import Element


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tol', type=float, default=1e-4)
    a = ap.parse_args()
    rows = []
    for c in json.loads(a.inputs.read_text(encoding='utf-8'))['conditions']:
        L = np.asarray(c['lattice'], float)
        frac = np.asarray(c['polar'], float)
        species = [Element.from_Z(int(z)).symbol for z in c['z']]
        ps = to_structure(c['z'], frac, L)
        gauges = pv.polar_permutations(pv.cell_operations(ps, pv.PRIMARY), species, frac, L)
        ch = np.linalg.cholesky(L @ L.T)
        Q = np.linalg.solve(ch, L)
        # since the 2026-12-15 fix, polar_permutations returns the strain-frame rotation; the legacy lab-frame
        # rotation L^-1 W^T L is rebuilt here so 'residual_current' keeps meaning the pre-fix formula
        labs = [np.linalg.inv(L) @ w.T @ L for _, w, _ in gauges]
        for f in c['families']:
            e = np.asarray(f['e'], float)
            cur = max((np.linalg.norm(r.T @ e @ r - e) for r in labs), default=0.)
            u = np.asarray(f['u'], float)
            fix = max((np.linalg.norm(pv.apply_gauge(u, e, p, w, rot)[1] - e) for p, w, rot in gauges), default=0.)
            rows.append(dict(condition=c['polar_condition_id'], family=f['family_id'], category=f['category'],
                             fold=c['fold'], gauges=len(gauges), lattice_is_cholesky_oriented=bool(np.allclose(Q, np.eye(3), atol=1e-8)),
                             strain_norm=float(np.linalg.norm(e)), residual_current=float(cur), residual_frame_consistent=float(fix)))
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / 'gauge_frame_scope.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    conds = {r['condition'] for r in rows}
    bad = [r for r in rows if r['residual_current'] > a.tol]
    summ = dict(tolerance=a.tol, conditions=len(conds), families=len(rows),
                conditions_not_cholesky_oriented=len({r['condition'] for r in rows if not r['lattice_is_cholesky_oriented']}),
                conditions_with_nontrivial_gauges=len({r['condition'] for r in rows if r['gauges'] > 1}),
                families_failing_current=len(bad), conditions_failing_current=len({r['condition'] for r in bad}),
                families_failing_frame_consistent=sum(r['residual_frame_consistent'] > a.tol for r in rows),
                max_residual_current=max(r['residual_current'] for r in rows),
                max_residual_frame_consistent=max(r['residual_frame_consistent'] for r in rows),
                failing_by_category={k: sum(r['category'] == k for r in bad) for k in sorted({r['category'] for r in rows})})
    (a.out / 'gauge_frame_scope.json').write_text(json.dumps(dict(note=__doc__, summary=summ), indent=1) + '\n',
                                                 encoding='utf-8', newline='\n')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
