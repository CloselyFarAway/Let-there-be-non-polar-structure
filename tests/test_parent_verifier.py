import unittest
import warnings

import numpy as np

try:
    from pymatgen.core import Lattice, Structure
    from data_pipeline import parent_verifier as pv
except ImportError:  # pragma: no cover
    pv = None

SPECIES = ['Ba', 'Ti', 'O', 'O', 'O']


def perovskite(a=4.0, c=4.0, dz_ti=0., dz_o=(0., 0., 0.)):
    """ABO3: Ba (0,0,0), Ti (.5,.5,.5), O apical (.5,.5,0), O equatorial (.5,0,.5), (0,.5,.5)."""
    frac = [[0, 0, 0], [.5, .5, .5 + dz_ti], [.5, .5, 0 + dz_o[0]], [.5, 0, .5 + dz_o[1]], [0, .5, .5 + dz_o[2]]]
    return Structure(Lattice.tetragonal(a, c), SPECIES, frac)


POLAR = dict(a=4.0, c=4.04, dz_ti=.02, dz_o=(-.01, -.015, -.015))       # P4mm


@unittest.skipIf(pv is None, 'pymatgen unavailable')
class ParentVerifierTest(unittest.TestCase):
    def setUp(self):
        warnings.filterwarnings('ignore')
        self.polar = perovskite(**POLAR)

    def verify(self, parent):
        rec = {}
        arrays = pv.verify_pair(self.polar, parent, rec)
        return rec, arrays

    def test_cubic_parent_verified(self):
        rec, arrays = self.verify(perovskite(4.02, 4.02))
        self.assertEqual(rec['polar_sg'], 99)
        self.assertEqual(rec['parent_sg'], 221)
        self.assertEqual(rec['checks']['embedding']['operation_ratio'], 6.0)
        self.assertAlmostEqual(np.abs(np.asarray(arrays['u']).mean(axis=0)).max(), 0., places=12)
        self.assertIn('Ti', rec['species_displacement'])

    def test_source_correspondence_keeps_unwrapped_frames(self):
        parent = perovskite(4.02, 4.02)
        shifted = Structure(parent.lattice, SPECIES, parent.frac_coords + np.array([0, 0, 1.]))  # path-unwrapped image
        rec = {}
        arrays = pv.verify_pair(self.polar, shifted, rec, source_correspondence=True)
        self.assertEqual(rec['common_cell']['correspondence'], 'source_frame_order')
        self.assertEqual(rec['parent_sg'], 221)
        self.assertAlmostEqual(float(np.asarray(arrays['frac'][1] - arrays['frac'][0])[:, 2].mean()), 1 + .004, places=12)

    def test_parent_ops_not_lost_in_hexagonal_supercell(self):
        hexagonal = [[1, -1, 0], [0, 1, -1], [1, 1, 1]]                      # det 3, R3m conventional cell
        cubic = Structure(Lattice.cubic(4.0), SPECIES, perovskite().frac_coords)
        polar = cubic.copy()
        polar.translate_sites([1], [.01, .01, .01])                           # Ti along [111]: R3m
        polar.make_supercell(hexagonal)
        parent = cubic.copy()
        parent.make_supercell(hexagonal)
        rec = {}
        pv.verify_pair(polar, parent, rec)
        self.assertEqual((rec['polar_sg'], rec['parent_sg']), (160, 221))
        self.assertEqual(rec['checks']['embedding']['operation_ratio'], 8.0)     # |m-3m| / |3m|

    def test_unique_operations_modulo_lattice(self):
        ops = pv.unique_operations(self.polar, pv.PRIMARY)
        self.assertEqual(len(ops), 8)

    def test_failures(self):
        with self.assertRaisesRegex(pv.PairFailure, 'parent_is_polar'):
            self.verify(perovskite(4.0, 4.04, .01, (0, 0, 0)))
        bad = Structure(Lattice.cubic(4.), ['Ba', 'Ti', 'O', 'O', 'F'], perovskite().frac_coords)
        with self.assertRaisesRegex(pv.PairFailure, 'composition_mismatch'):
            self.verify(bad)

    def test_families_variants_and_subgroup(self):
        _, cub1 = self.verify(perovskite(4.02, 4.02))
        _, cub2 = self.verify(perovskite(4.05, 4.05))
        rec, tet = self.verify(perovskite(4.0, 4.04))                  # P4/mmm
        # matcher's min-RMS correspondence puts the parent c axis on polar b; the re-basing resolves it
        self.assertEqual(rec['common_cell']['correspondence'], 'polar_consistent_alternative')
        self.assertEqual(rec['parent_sg'], 123)
        p_ops = cub1['polar_ops']
        self.assertIsNotNone(pv.relate(cub1['parent_ops'], cub2['parent_ops'], p_ops, 'equal'))
        self.assertIsNone(pv.relate(tet['parent_ops'], cub1['parent_ops'], p_ops, 'equal'))
        self.assertIsNotNone(pv.relate(tet['parent_ops'], cub1['parent_ops'], p_ops, 'sub'))
        lat0 = np.asarray(cub1['lattice'][0])
        d = pv.distances((cub1['u'], cub1['e']), (cub2['u'], cub2['e']), lat0)
        self.assertLess(d['coordinate_rms_angstrom'], 1e-9)       # same internal geometry
        self.assertGreater(d['strain_frobenius'], 1e-3)           # different strain -> distinct variant
        self.assertAlmostEqual(d['joint_gamma_1'], np.hypot(d['coordinate_rms_angstrom'], d['strain_frobenius']))

    def test_relate_shift_along_polar_axis(self):
        _, cub = self.verify(perovskite(4.02, 4.02))
        p_ops = cub['polar_ops']
        moved = [pv.shifted(h, np.array([0, 0, .137])) for h in cub['parent_ops']]
        self.assertIsNotNone(pv.relate(cub['parent_ops'], moved, p_ops, 'equal'))
        off_axis = [pv.shifted(h, np.array([.25, 0, 0])) for h in cub['parent_ops']]
        self.assertIsNone(pv.relate(cub['parent_ops'], off_axis, p_ops, 'equal'))

    def test_gauge_images(self):
        _, arr = self.verify(perovskite(4.02, 4.02))
        lat0, frac0 = np.asarray(arr['lattice'][0]), np.asarray(arr['frac'][0])
        gauges = pv.polar_permutations(arr['polar_ops'], arr['species'], frac0, lat0)
        self.assertEqual(len(gauges), 8)
        rng = np.random.default_rng(0)
        u = rng.normal(size=(5, 3)) * .01
        u -= u.mean(axis=0)
        e = np.diag([.01, -.02, .03])
        perm, w_rot, rot = gauges[3]
        image = pv.apply_gauge(u, e, perm, w_rot, rot)
        raw, best, _ = pv.gauge_min_distances((u, e), image, gauges, lat0)
        self.assertLess(best['joint_gamma_1'], 1e-12)
        self.assertGreaterEqual(raw['joint_gamma_1'], best['joint_gamma_1'])

    def test_gauge_identity_non_cholesky_lattice(self):
        """A verified reference is its own gauge image when the polar lattice is not Cholesky-oriented (audit D7)."""
        th = .7
        r = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.]]) @ \
            np.array([[1, 0, 0], [0, np.cos(.4), -np.sin(.4)], [0, np.sin(.4), np.cos(.4)]])

        def rotated(s):
            return Structure(Lattice(s.lattice.matrix @ r), s.species, s.frac_coords)
        rec = {}
        arr = pv.verify_pair(rotated(self.polar), rotated(perovskite(4.02, 4.02)), rec)
        lat0, frac0 = np.asarray(arr['lattice'][0]), np.asarray(arr['frac'][0])
        q = np.linalg.solve(np.linalg.cholesky(lat0 @ lat0.T), lat0)
        self.assertGreater(np.abs(q - np.eye(3)).max(), .1)               # really non-Cholesky
        gauges = pv.polar_permutations(arr['polar_ops'], arr['species'], frac0, lat0)
        self.assertEqual(len(gauges), 8)
        u, e = np.asarray(arr['u']), np.asarray(arr['e'])
        self.assertGreater(np.linalg.norm(e), 1e-3)
        lab_fail = 0.
        for perm, w_rot, rot in gauges:
            gu, ge = pv.apply_gauge(u, e, perm, w_rot, rot)
            self.assertLess(np.abs(pv._wrap(gu - u)).max(), 1e-9)
            self.assertLess(np.linalg.norm(ge - e), 1e-9)
            lab = np.linalg.inv(lat0) @ w_rot.T @ lat0                       # legacy lab-frame rotation
            lab_fail = max(lab_fail, float(np.linalg.norm(lab.T @ e @ lab - e)))
        self.assertGreater(lab_fail, 1e-4)                                  # the old formula fails here

    def test_noise_rms_matches_centered_covariance(self):
        import torch
        from models.stage1.deformation_metric import centered_covariance
        s = np.array([.01, .02, .05, .03])
        cov = centered_covariance(torch.tensor(s))
        self.assertAlmostEqual(pv.noise_rms_centered(s), float(np.sqrt(cov.trace() / len(s))), places=12)

    def test_structure_hash_order_sensitive(self):
        a = perovskite()
        b = Structure(a.lattice, list(reversed(SPECIES)), a.frac_coords[::-1])
        self.assertEqual(pv.structure_hash(a), pv.structure_hash(perovskite()))
        self.assertNotEqual(pv.structure_hash(a), pv.structure_hash(b))


if __name__ == '__main__':
    unittest.main()
