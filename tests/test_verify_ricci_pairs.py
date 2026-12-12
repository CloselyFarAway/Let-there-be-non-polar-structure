import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_pipeline.verify_ricci_pairs import (DEFAULT_NAME_MAP, embedding, lattice_from_strain, operations,
                                              source_named_review, strain_from_lattices, trajectory, verify)


def perovskite(a=4.0, c=4.0, dz_ti=0.0, dz_o=0.0, b=None):
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice.from_parameters(a, b or a, c, 90, 90, 90), ['Ba', 'Ti', 'O', 'O', 'O'],
                     [[0, 0, 0], [.5, .5, .5 + dz_ti], [.5, .5, dz_o], [.5, 0, .5 + dz_o], [0, .5, .5 + dz_o]])


class Fixture:
    """Synthetic Ricci-like record: polar P4mm, relaxed Pm-3m, unrelaxed Pm-3m."""

    def __init__(self, tmp, polar, relaxed, unrelaxed=None, nonpolar_sg='Pm-3m'):
        unrelaxed = unrelaxed or relaxed
        self.cache, names = {}, {}
        for sid, s, name in (('p', polar, 'polar structure'), ('r', relaxed, 'nonpolar structure'),
                             ('u', unrelaxed, 'unrelaxed nonpolar structure')):
            path = Path(tmp) / f'archive_{sid}.json'
            path.write_text(json.dumps(s.as_dict()), encoding='utf-8')
            self.cache[sid], names[sid] = path, name
        self.raw = dict(id='c1', identifier='mp-1', formula='BaTiO3', structures=[{'id': i} for i in 'pru'],
                        data=dict(Polar=dict(spacegroup='P4mm'),
                                  Nonpolar={'spacegroup': nonpolar_sg, 'spacegroup|pseudo': nonpolar_sg},
                                  Polarization=dict(value=20.)))
        self.review = source_named_review(self.raw, names, DEFAULT_NAME_MAP)

    def run(self, kind='relaxed'):
        rec = {}
        verify(self.raw, self.review, self.cache, kind, rec)
        return rec


class VerifyRicciPairs(unittest.TestCase):
    def test_strain_roundtrip(self):
        rng = np.random.default_rng(0)
        lat = np.eye(3) * 4 + rng.normal(scale=.2, size=(3, 3))
        target = lat @ (np.eye(3) + rng.normal(scale=.05, size=(3, 3)))
        e = strain_from_lattices(lat, target)
        back = lattice_from_strain(lat, e)
        self.assertTrue(np.allclose(back @ back.T, target @ target.T, atol=1e-10))

    def test_valid_pair_passes_all_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp, perovskite(c=4.08, dz_ti=.02, dz_o=-.01), perovskite())
            rec = f.run()
        em = rec['checks']['embedding']
        self.assertLess(em['site_residual_angstrom'], 1e-8)
        self.assertEqual(em['operation_ratio'], 6.0)          # |Pm-3m| / |P4mm| = 48 / 8
        self.assertEqual((rec['polar_sg'], rec['reference_sg']), (99, 221))
        self.assertLess(rec['checks']['reconstruction']['gram_relative_residual'], 1e-12)
        self.assertAlmostEqual(rec['strain_frobenius'], abs(np.log(4.0 / 4.08)), places=10)

    def test_reference_without_polar_symmetry_is_held(self):
        # Orthorhombic Pmmm reference: centrosymmetric, but the polar 4-fold axis is not a symmetry of it.
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp, perovskite(c=4.08, dz_ti=.02), perovskite(b=4.12, c=4.2), nonpolar_sg='Pmmm')
            rec = {}
            with self.assertRaisesRegex(ValueError, 'polar_group_not_embedded_in_reference'):
                verify(f.raw, f.review, f.cache, 'relaxed', rec)
        self.assertGreater(rec['checks']['embedding']['metric_residual'], 1e-3)

    def test_embedding_detects_site_violation(self):
        s = perovskite(c=4.08, dz_ti=.02)
        ops = operations(s, .01)
        species = [x.specie.symbol for x in s]
        frac = np.array(s.frac_coords)
        self.assertLess(embedding(ops, species, frac, s.lattice.matrix)[0], 1e-8)
        frac[3, 0] += .01                                   # one O moved 0.04 A off the 4-fold orbit
        site, _ = embedding(ops, species, frac, s.lattice.matrix)
        self.assertGreater(site, .02)

    def test_strain_cap_and_polarity(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Isotropic 19% expansion: within the matcher's length tolerance, but
            # ||E||_F = sqrt(3) log(4.75/4) = 0.298 > log(1.3) = 0.262.
            big = Fixture(tmp, perovskite(a=4.75, c=4.8, dz_ti=.02), perovskite(), nonpolar_sg='Pm-3m')
            with self.assertRaisesRegex(ValueError, 'strain_exceeds_model_cap'):
                big.run()
        with tempfile.TemporaryDirectory() as tmp:
            polar_ref = Fixture(tmp, perovskite(c=4.08, dz_ti=.02), perovskite(c=4.08, dz_ti=.03), nonpolar_sg='P4mm')
            with self.assertRaisesRegex(ValueError, 'endpoint_polarity_mismatch'):
                polar_ref.run()

    def test_trajectory_record_loads_as_linear_path(self):
        import torch
        from models.stage1.flow import conditional_state
        from models.stage1.train_flow import load_paths
        with tempfile.TemporaryDirectory() as tmp:
            rec = Fixture(tmp, perovskite(c=4.08, dz_ti=.02, dz_o=-.01), perovskite()).run()
            rec['status'] = 'verified'
            path = Path(tmp) / 'paths.json'
            path.write_text(json.dumps(dict(trajectories=[trajectory(rec)])), encoding='utf-8')
            (r, t), = load_paths(path, dtype=torch.float64)
        self.assertEqual(r['times'], [0., 1.])
        (x, e), _ = conditional_state(t, 1., torch.zeros_like(t.polar), path_kind='linear')
        self.assertTrue(torch.allclose(x, t.offsets[-1]) and torch.allclose(e, t.strains[-1]))
        recon = lattice_from_strain(np.array(rec['lattice'][0]), e.numpy())
        target = np.array(rec['lattice'][1])
        self.assertTrue(np.allclose(recon @ recon.T, target @ target.T, atol=1e-10))


if __name__ == '__main__':
    unittest.main()
