import unittest
from data_pipeline.bcs import parse_candidates, extract_ideal, BCSError, normalize_transform, matrix_fields, BCSClient

class BCSTests(unittest.TestCase):
    def test_candidates(self):
        html = """<h3>Select minimal supergroups of space group 99</h3><table>
        <tr><td>9</td><td><input name="cs" type="checkbox" value="9" checked></td>
        <td>P4/mmm</td><td>123</td><td>2</td><td>1</td><td>a b c;0 0 0</td>
        <td>valid</td><td>valid</td></tr></table>"""
        c = parse_candidates(html)[0]
        self.assertEqual(c["sg"], 123)
        self.assertTrue(c["lattice_valid"] and c["wyckoff_valid"])
        self.assertTrue(c["checked"])

    def test_unknown_page(self):
        with self.assertRaises(BCSError):
            parse_candidates("<html>Server error</html>")

    def test_ideal(self):
        text = "123\n4 4 4 90 90 90\n1\nBa 1 - 0 0 0"
        self.assertEqual(extract_ideal("<b>Idealized structure (supergroup setting)</b><pre>"+text+"</pre>"), text)
        self.assertIsNone(extract_ideal("<p>No result</p>"))

    def test_transform_free_origin(self):
        examples = {
            "-2b,a,c ; 1/4,0,t": "-2b a c ; 1/4 0 0",
            "a,b,2c ; 0,0,2t": "a b 2c ; 0 0 0",
            "c,b,-a ; -t,1/4,0": "c b -a ; 0 1/4 0",
            "a,-c,b ; 0,t,1/4": "a -c b ; 0 0 1/4",
            "a b c ; 1/4+t -1/2r 1/2": "a b c ; 1/4 0 1/2",
        }
        for raw, expected in examples.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_transform(raw), expected)
        with self.assertRaises(BCSError):
            normalize_transform("a,b,c ; 0,foo,0")

    def test_numeric_matrix_fields(self):
        self.assertEqual(matrix_fields("-2b,a,c ; 1/4,0,t"), {
            "x1":"0", "x2":"1", "x3":"0", "x4":"1/4",
            "y1":"-2", "y2":"0", "y3":"0", "y4":"0",
            "z1":"0", "z2":"0", "z3":"1", "z4":"0"})
        self.assertEqual(matrix_fields("a,-c,b ; 0,t,1/4"), {
            "x1":"1", "x2":"0", "x3":"0", "x4":"0",
            "y1":"0", "y2":"0", "y3":"1", "y4":"0",
            "z1":"0", "z2":"-1", "z3":"0", "z4":"1/4"})
        self.assertEqual(matrix_fields("a/2+b/2,-a/2+b/2,c ; 0,0,0")["x2"], "-1/2")
        with self.assertRaises(BCSError):
            matrix_fields("a,a,c ; 0,0,0")

    def test_mysuper_payload(self):
        from unittest.mock import Mock
        client = BCSClient.__new__(BCSClient)
        client.call = Mock(return_value="<html>fixture</html>")
        client.pseudo("example", 2.0, {"sg": 31, "transform": "-2b,a,c ; 1/4,0,t"})
        tool, payload = client.call.call_args.args
        self.assertEqual(tool, "PSEUDO")
        self.assertEqual(payload["what"], "mysuper")
        self.assertEqual(payload["trmat_abc"], "")
        self.assertEqual(payload["y1"], "-2")
        self.assertEqual(payload["x4"], "1/4")
        self.assertEqual(payload["origin"], "yes")

if __name__ == "__main__":
    unittest.main()
