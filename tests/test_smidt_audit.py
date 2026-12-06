import json
from pathlib import Path
import tempfile
import unittest

from data_pipeline.audit_smidt import audit, expected_space_groups


class SmidtAuditTests(unittest.TestCase):
    def test_expected_sg(self):
        self.assertEqual(expected_space_groups('Pc (No. 7) → P2_1/c (No. 14)'), (7,14))
        self.assertEqual(expected_space_groups('unknown'), (None,None))

    def test_read_only_audit(self):
        try:
            from pymatgen.core import Structure, Lattice
        except ImportError:
            self.skipTest('pymatgen required')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'raw'
            folder = root / 'development' / 'smidt' / 'mp-1'
            folder.mkdir(parents=True)
            lattice = Lattice.tetragonal(4, 4.2)
            z = [56,22,8,8,8]
            coords = [[0,0,0],[.5,.5,.56],[.5,.5,0],[.5,0,.5],[0,.5,.5]]
            polar = Structure(lattice,z,coords)
            coords[1][2] = .5
            parent = Structure(lattice,z,coords)
            downloads = []
            for role, ident, s in [('polar_mp','mp-1',polar),
                                    ('parent_mp_candidate','mp-2',parent),
                                    ('archive_candidate','archived-parent',parent)]:
                path = folder / (ident + '.json')
                path.write_text(json.dumps(s.as_dict()))
                downloads.append(dict(role=role,id=ident,structure_json=path.relative_to(root).as_posix()))
            seed = dict(seed_id='test',polar_mpid='mp-1',parent_id='mp-2',
                        historical_polar_ids=['mp-100'],historical_parent_ids=['mp-2'],
                        reported_space_groups='P4mm (No. 99) → P4/mmm (No. 123)',downloads=downloads)
            (folder / 'seed_0001.json').write_text(json.dumps(seed))
            before = {p:p.read_bytes() for p in folder.glob('*.json')}
            out = Path(tmp) / 'out'
            report = audit(root,out,[0.01])
            self.assertEqual(report['summary']['n_seed_rows'],1)
            self.assertEqual(report['summary']['n_rows_with_historical_alias'],1)
            r = report['records'][0]
            self.assertTrue(r['current_pair_sweep']['0.01']['polarity_ok'])
            self.assertEqual(r['archive_candidates'][0]['role'],'unresolved')
            self.assertEqual(r['archive_candidates'][0]['parent_comparison']['status'],'matched_under_screen')
            self.assertTrue((out/'current_symmetry.csv').is_file())
            self.assertEqual(before,{p:p.read_bytes() for p in folder.glob('*.json')})


if __name__ == '__main__':
    unittest.main()
