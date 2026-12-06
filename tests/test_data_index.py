import tempfile
import unittest
from pathlib import Path
from data_pipeline.index import read_index

class IndexTests(unittest.TestCase):
    def test_historical_alias_and_external_partition(self):
        try:
            from openpyxl import Workbook
        except ImportError:
            self.skipTest("Install requirements-data.txt")
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            w = Workbook()
            s = w.active
            s.title = "Ferroelectric Database"
            s.append(["Source","MP ID(nonpolar mpid)","Formula","Space Group (polar → nonpolar)"])
            s.append(["Smidt 2020","mp-1 (mvc-2)","AB","P1"])
            s.append(["Ricci 2024(tier 1)","mp-3","AB","P1"])
            s.append(["Zhang 2025","mp-4","AB","P1"])
            n = w.create_sheet("Notes")
            n.append(["Ricci 2024: mp-30 -> mp-3 (AB): updated."])
            w.save(path / "test.xlsx")
            (path / "meta.json").write_text(json.dumps([{"id":"c1","project":"ferroelectrics_ext","identifier":"mp-30","structures":[{"id":"s1"}]}]))
            rows = read_index(path / "test.xlsx", path)
            self.assertEqual(rows[0]["parent_id"], "mvc-2")
            self.assertEqual(rows[1]["contributions"][0]["structure_ids"], ["s1"])
            self.assertEqual(rows[2]["partition"], "external_test")
            self.assertEqual(rows[2]["contributions"], [])

    def test_parent_aliases_and_row_specific_records(self):
        try:
            from openpyxl import Workbook
        except ImportError:
            self.skipTest("Install requirements-data.txt")
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            w = Workbook()
            s = w.active
            s.title = "Ferroelectric Database"
            s.append(["Source","MP ID(nonpolar mpid)","Formula","Space Group (polar → nonpolar)"])
            s.append(["Smidt 2020","mp-1 (mp-2)","AB","P1"])
            s.append(["Smidt 2020","mp-3 (mp-4)","AB","P1"])
            s.append(["Smidt 2020","mp-3 (mp-4)","AB","P1"])
            n = w.create_sheet("Notes")
            n.append(["Smidt 2020: mp-11 -> mp-1 (AB): polar ID updated to current MP ID (matched by nonpolar ID)."])
            n.append(["Smidt 2020: mvc-22 -> mp-2 (AB): nonpolar mvc ID mapped to current MP ID."])
            n.append(["Smidt 2020 row 3: mp-44 -> mp-4 (AB): nonpolar ID merged in current MP."])
            w.save(path / "test.xlsx")
            records = [
                ("a", "mp-11", "mvc-22"),
                ("b", "mp-3", "mp-44"),
                ("c", "mp-3", "mp-4"),
            ]
            (path / "meta.json").write_text(json.dumps([
                {"id": cid, "project": "ferroelectrics",
                 "data": {"polar": {"mpid": p}, "nonpolar": {"mpid": q}}}
                for cid, p, q in records]))
            rows = read_index(path / "test.xlsx", path)
            self.assertEqual(rows[0]["historical_polar_ids"], ["mp-1", "mp-11"])
            self.assertEqual(rows[0]["historical_parent_ids"], ["mp-2", "mvc-22"])
            self.assertEqual(rows[0]["parent_id"], "mp-2")
            self.assertEqual(rows[1]["historical_parent_ids"], ["mp-44"])
            self.assertEqual(rows[2]["historical_parent_ids"], ["mp-4"])
            self.assertEqual([[c["id"] for c in r["contributions"]] for r in rows],
                             [["a"], ["b"], ["c"]])

    def test_merged_parent_id_keeps_archive_match(self):
        try:
            from openpyxl import Workbook
        except ImportError:
            self.skipTest("Install requirements-data.txt")
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            w = Workbook()
            s = w.active
            s.title = "Ferroelectric Database"
            s.append(["Source","MP ID(nonpolar mpid)","Formula","Space Group (polar → nonpolar)"])
            # Two old parents merged into mp-5 in current MP; rows were merged into one.
            s.append(["Smidt 2020","mp-1 (mp-5)","AB","P1"])
            n = w.create_sheet("Notes")
            n.append(["Smidt 2020: mp-50 -> mp-5 (AB): nonpolar ID merged in current MP."])
            n.append(["Smidt 2020: mp-51 -> mp-5 (AB): nonpolar ID merged in current MP."])
            w.save(path / "test.xlsx")
            meta = [{"id": "c%d" % i, "project": "ferroelectrics", "structures": [{"id": "s%d" % i}],
                     "data": {"polar": {"mpid": "mp-1"}, "nonpolar": {"mpid": old}}}
                    for i, old in enumerate(["mp-50", "mp-51", "mp-99"])]
            (path / "meta.json").write_text(json.dumps(meta))
            row = read_index(path / "test.xlsx", path)[0]
            self.assertEqual(row["parent_id"], "mp-5")
            self.assertEqual(row["historical_parent_ids"], ["mp-5", "mp-50", "mp-51"])
            self.assertEqual([c["id"] for c in row["contributions"]], ["c0", "c1"])

    def test_row_specific_alias_applies_to_that_row_only(self):
        try:
            from openpyxl import Workbook
        except ImportError:
            self.skipTest("Install requirements-data.txt")
        import json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            w = Workbook()
            s = w.active
            s.title = "Ferroelectric Database"
            s.append(["Source","MP ID(nonpolar mpid)","Formula","Space Group (polar → nonpolar)"])
            # Row 2 was originally mp-50; row 3 always had mp-5. Same pair now.
            s.append(["Smidt 2020","mp-1 (mp-5)","AB","P1"])
            s.append(["Smidt 2020","mp-1 (mp-5)","AB","P1"])
            n = w.create_sheet("Notes")
            n.append(["Smidt 2020 row 2: mp-50 -> mp-5 (AB): nonpolar ID merged in current MP."])
            w.save(path / "test.xlsx")
            meta = [{"id": "c%d" % i, "project": "ferroelectrics", "structures": [{"id": "s%d" % i}],
                     "data": {"polar": {"mpid": "mp-1"}, "nonpolar": {"mpid": old}}}
                    for i, old in enumerate(["mp-50", "mp-5"])]
            (path / "meta.json").write_text(json.dumps(meta))
            rows = read_index(path / "test.xlsx", path)
            self.assertEqual([c["id"] for c in rows[0]["contributions"]], ["c0"])
            # A row-specific note names the archived ID for that row only.
            self.assertEqual(rows[0]["historical_parent_ids"], ["mp-50"])
            self.assertEqual(rows[0]["parent_id"], "mp-5")
            self.assertEqual([c["id"] for c in rows[1]["contributions"]], ["c1"])
            self.assertEqual(rows[1]["historical_parent_ids"], ["mp-5"])

class StoreTests(unittest.TestCase):
    def test_missing_structure_is_reported_not_written(self):
        try:
            from data_pipeline.download import store_structure
            import pymatgen.core  # noqa: F401
        except ImportError:
            self.skipTest("Install requirements-data.txt")
        with tempfile.TemporaryDirectory() as d:
            prefix = Path(d) / "references" / "mp-1"
            with self.assertRaises(LookupError):
                store_structure(prefix, lambda: None)
            self.assertFalse(prefix.with_suffix(".json").exists())

if __name__ == "__main__":
    unittest.main()
