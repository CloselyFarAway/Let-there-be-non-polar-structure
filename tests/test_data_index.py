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

if __name__ == "__main__":
    unittest.main()
