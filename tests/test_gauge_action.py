"""Gauge action of polar operations on (U, E): group laws, metric invariance, geometry consistency.

Group-law tests use arbitrary (non-symmetric) states; the fixed-point test (a verified
reference is its own image) is separate. Synthetic cases are exact; real-material
regression cases come from the frozen multimodal conditions.
"""
import json
from pathlib import Path
import unittest
import warnings

import numpy as np

try:
    from pymatgen.core import Lattice, Structure, Element
    from data_pipeline import parent_verifier as pv
    from data_pipeline.verify_ricci_pairs import lattice_from_strain
except ImportError:  # pragma: no cover
    pv = None

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ROOT / 'stage1_multimodal_results' / 'multimodal_v1' / 'inputs' / 'conditions.json'
SPECIES = ['Ba', 'Ti', 'O', 'O', 'O']


def rotation(a, b):
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rz @ rx


def perovskite(a, c, dz_ti=0., dz_o=(0., 0., 0.), r=np.eye(3)):
    frac = [[0, 0, 0], [.5, .5, .5 + dz_ti], [.5, .5, 0 + dz_o[0]], [.5, 0, .5 + dz_o[1]], [0, .5, .5 + dz_o[2]]]
    return Structure(Lattice(Lattice.tetragonal(a, c).matrix @ r), SPECIES, frac)


def legacy_apply(u, e, perm, w, lat0):
    """Pre-2026-12-15 implementation: lab-frame rotation, orthogonal conjugation."""
    rot = np.linalg.inv(lat0) @ w.T @ lat0
    new = np.empty_like(u)
    new[perm] = u @ w.T
    return new, rot.T @ e @ rot


def find_op(gauges, w, t, ops):
    for k, ((_, wk, _), (_, tk)) in enumerate(zip(gauges, ops)):
        if np.abs(wk - w).max() < 1e-6 and np.abs(pv._wrap(tk - t)).max() <= pv.OP_TOL:
            return k
    raise AssertionError('operation not found')


@unittest.skipIf(pv is None, 'pymatgen unavailable')
class GaugeActionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('ignore')
        r = rotation(.7, .4)                                        # non-Cholesky-oriented polar lattice
        polar = perovskite(4.0, 4.04, .02, (-.01, -.015, -.015), r)    # P4mm
        arr = pv.verify_pair(polar, perovskite(4.02, 4.02, r=r), {})
        cls.lat0, cls.frac0 = np.asarray(arr['lattice'][0]), np.asarray(arr['frac'][0])
        cls.ref = (np.asarray(arr['u']), np.asarray(arr['e']))
        ops = arr['polar_ops']
        g = pv.polar_permutations(ops, arr['species'], cls.frac0, cls.lat0)
        assert len(g) == len(ops)
        cls.gauges, cls.ops = g, ops
        rng = np.random.default_rng(1)
        cls.states = []
        for _ in range(3):                                        # arbitrary, not symmetric
            u = rng.normal(size=(5, 3)) * .02
            m = rng.normal(size=(3, 3)) * .03
            cls.states.append((u - u.mean(0), (m + m.T) / 2))

    def act(self, k, s):
        return pv.apply_gauge(*s, *self.gauges[k])

    def assertState(self, a, b, tol=1e-12):
        self.assertLess(np.abs(a[0] - b[0]).max(), tol)
        self.assertLess(np.abs(a[1] - b[1]).max(), tol)

    def test_lattice_not_cholesky_oriented(self):
        q = np.linalg.solve(np.linalg.cholesky(self.lat0 @ self.lat0.T), self.lat0)
        self.assertGreater(np.abs(q - np.eye(3)).max(), .1)
        self.assertEqual(len(self.gauges), 8)
        self.assertTrue(any(np.abs(w - np.eye(3)).max() > 0 and abs(np.trace(w) - 1) < 1e-9 for _, w, _ in self.gauges))

    def test_identity(self):
        k = find_op(self.gauges, np.eye(3), np.zeros(3), self.ops)
        for s in self.states:
            self.assertState(self.act(k, s), s)

    def test_inverse(self):
        for i, (_, w, _) in enumerate(self.gauges):
            t = self.ops[i][1]
            wi = np.rint(np.linalg.inv(w))
            j = find_op(self.gauges, wi, -wi @ t, self.ops)
            for s in self.states:
                self.assertState(self.act(j, self.act(i, s)), s)
                self.assertState(self.act(i, self.act(j, s)), s)

    def test_composition(self):
        # applying g_i then g_j equals g_k with W_k = W_j W_i, w_k = W_j w_i + w_j (column convention)
        for i, (pi, wi, _) in enumerate(self.gauges):
            for j, (pj, wj, _) in enumerate(self.gauges):
                k = find_op(self.gauges, wj @ wi, wj @ self.ops[i][1] + self.ops[j][1], self.ops)
                np.testing.assert_array_equal(self.gauges[k][0], pj[pi])     # site permutations compose
                for s in self.states:
                    self.assertState(self.act(j, self.act(i, s)), self.act(k, s))

    def test_fixed_point_of_verified_reference(self):
        # separate from the group identity: a reference whose parent contains every polar op is a fixed point
        self.assertGreater(np.linalg.norm(self.ref[1]), 1e-3)
        for k in range(len(self.gauges)):
            img = self.act(k, self.ref)
            self.assertLess(np.abs(pv._wrap(img[0] - self.ref[0])).max(), 1e-9)
            self.assertLess(np.linalg.norm(img[1] - self.ref[1]), 1e-9)
        # an arbitrary state is not a fixed point
        s = self.states[0]
        self.assertGreater(max(np.linalg.norm(self.act(k, s)[1] - s[1]) for k in range(len(self.gauges))), 1e-3)

    def test_previous_implementation_fails(self):
        worst = 0.
        for perm, w, _ in self.gauges:
            worst = max(worst, float(np.linalg.norm(legacy_apply(*self.ref, perm, w, self.lat0)[1] - self.ref[1])))
        self.assertGreater(worst, 1e-3)

    def test_common_gauge_preserves_distances(self):
        a, b = self.states[0], self.states[1]
        d0 = pv.distances(a, b, self.lat0)
        for k in range(len(self.gauges)):
            d = pv.distances(self.act(k, a), self.act(k, b), self.lat0)
            for key in ('coordinate_rms_angstrom', 'strain_frobenius', 'joint_gamma_1', 'joint_gamma_10'):
                self.assertAlmostEqual(d[key], d0[key], places=12, msg=key)

    def test_gauge_min_invariant_under_independent_gauges(self):
        a, b = self.states[0], self.states[2]
        _, best0, _ = pv.gauge_min_distances(a, b, self.gauges, self.lat0)
        for i in range(len(self.gauges)):
            for j in range(len(self.gauges)):
                _, best, gidx = pv.gauge_min_distances(self.act(i, a), self.act(j, b), self.gauges, self.lat0)
                for key, v in best0.items():
                    self.assertAlmostEqual(best[key], v, places=12, msg=key)
        # joint distance: coordinate and strain parts taken from the same gauge image
        _, best, gidx = pv.gauge_min_distances(a, b, self.gauges, self.lat0)
        k = gidx['joint_gamma_1']
        img = a if k is None else self.act(k, a)
        d = pv.distances(img, b, self.lat0)
        self.assertAlmostEqual(best['joint_gamma_1'], np.hypot(d['coordinate_rms_angstrom'], d['strain_frobenius']), places=12)

    def test_action_matches_relabelled_crystal(self):
        # the image state reconstructs the same crystal relabelled by x -> W x + w
        g0 = self.lat0 @ self.lat0.T
        for (perm, w, rot), (_, t) in zip(self.gauges, self.ops):
            for s in self.states:
                u2, e2 = pv.apply_gauge(*s, perm, w, rot)
                l1, l2 = lattice_from_strain(self.lat0, s[1]), lattice_from_strain(self.lat0, e2)
                winv = np.linalg.inv(w)
                np.testing.assert_allclose(l2 @ l2.T, winv.T @ (l1 @ l1.T) @ winv, atol=1e-12)
                x1, x2 = self.frac0 + s[0], self.frac0 + u2
                self.assertLess(np.abs(pv._wrap(x2[perm] - (x1 @ w.T + t))).max(), 1e-9)
                self.assertLess(np.abs(w.T @ g0 @ w - g0).max(), 1e-9)


@unittest.skipIf(pv is None or not CONDITIONS.exists(), 'frozen conditions unavailable')
class GaugeRealMaterialRegressionTest(unittest.TestCase):
    """mp-1019509: non-Cholesky lattice, exact polar symmetry. mp-550070 (BCS input): polar input only
    approximately symmetric (Cm at 0.01, P1 at 1e-3), exact parent -> conjugation form fails."""

    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings('ignore')
        from models.stage1.crystal_validity import to_structure
        want = ('mp-1019509@1d50a0646eaf', 'mp-550070@6405358b059d')
        cls.cases = {}
        for c in json.loads(CONDITIONS.read_text(encoding='utf-8'))['conditions']:
            if c['polar_condition_id'] in want:
                L, frac = np.asarray(c['lattice'], float), np.asarray(c['polar'], float)
                species = [Element.from_Z(int(z)).symbol for z in c['z']]
                ops = pv.cell_operations(to_structure(c['z'], frac, L), pv.PRIMARY)
                cls.cases[c['polar_condition_id']] = (L, pv.polar_permutations(ops, species, frac, L),
                                                      [(np.asarray(f['u'], float), np.asarray(f['e'], float))
                                                       for f in c['families']])
        assert len(cls.cases) == 2

    def residuals(self, cid, fn):
        L, gauges, fams = self.cases[cid]
        return [max(float(np.linalg.norm(fn(f, g, L)[1] - f[1])) for g in gauges) for f in fams]

    def test_non_cholesky_material(self):
        cid = 'mp-1019509@1d50a0646eaf'
        q = np.linalg.solve(np.linalg.cholesky(self.cases[cid][0] @ self.cases[cid][0].T), self.cases[cid][0])
        self.assertFalse(np.allclose(q, np.eye(3), atol=1e-8))
        new = self.residuals(cid, lambda f, g, L: pv.apply_gauge(*f, *g))
        old = self.residuals(cid, lambda f, g, L: legacy_apply(*f, g[0], g[1], L))
        self.assertLess(max(new), 1e-4)
        self.assertGreater(max(old), 1e-2)

    def test_approximately_symmetric_polar_input(self):
        cid = 'mp-550070@6405358b059d'
        new = self.residuals(cid, lambda f, g, L: pv.apply_gauge(*f, *g))
        conj = self.residuals(cid, lambda f, g, L: (f[0], g[2].T @ f[1] @ g[2]))
        self.assertLess(max(new), 1e-12)
        self.assertGreater(max(conj), 1e-4)

    def test_inverse_and_composition_approximate_polar(self):
        L, gauges, fams = self.cases['mp-550070@6405358b059d']
        rng = np.random.default_rng(3)
        m = rng.normal(size=(3, 3)) * .05
        s = (fams[0][0], (m + m.T) / 2)
        ws = [g[1] for g in gauges]
        for i, gi in enumerate(gauges):
            for j, gj in enumerate(gauges):
                k = next(k for k, w in enumerate(ws) if np.abs(w - gj[1] @ gi[1]).max() < 1e-6)
                a = pv.apply_gauge(*pv.apply_gauge(*s, *gi), *gj)
                b = pv.apply_gauge(*s, *gauges[k])
                self.assertLess(np.abs(a[1] - b[1]).max(), 1e-12)


if __name__ == '__main__':
    unittest.main()
