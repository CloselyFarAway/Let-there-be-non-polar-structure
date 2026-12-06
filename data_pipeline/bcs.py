"""First-pass BCS PSEUDO baseline, independent of Stage 1 training.

API protocol based on GSAS-II Bilbao BCS_API.py and SUBGROUPS.py;
see docs/BCS.md. No GSAS-II installation is required.
"""
import argparse
import base64
from fractions import Fraction
from getpass import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from .download import write_json, material_dir

SERVER = "https://cryst.ehu.es/apibcs/v1/run"
POLAR_POINT_GROUPS = {"1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"}


class BCSError(RuntimeError):
    pass


def normalize_transform(transform):
    """Set free origin parameters to zero; keep fixed rational shifts.

    PSEUDO mysuper accepts an abc transformation in space-separated form.
    The origin=yes search then optimizes the free polar origin.
    """
    parts = transform.strip().replace("−", "-").split(";")
    if len(parts) != 2:
        raise BCSError("Unexpected transformation syntax")

    def components(part):
        if "," in part:
            return [re.sub(r"\s+", "", x) for x in part.split(",")]
        return part.split()

    basis, origin = map(components, parts)
    if len(basis) != 3 or len(origin) != 3:
        raise BCSError("Expected three basis vectors and three origin components")
    if any(not re.fullmatch(r"[abc0-9+./-]+", x) for x in basis):
        raise BCSError("Unexpected basis transformation expression")
    shifts = []
    for expr in origin:
        if not re.fullmatch(r"[rst0-9+./-]+", expr):
            raise BCSError("Unexpected origin expression")
        terms = re.findall(r"[+-]?[^+-]+", expr)
        if not terms or "".join(terms) != expr:
            raise BCSError("Malformed origin expression")
        value = Fraction(0)
        for term in terms:
            # A term such as -t, 2t or 1/2r vanishes at zero;
            # do not replace the letter alone (2t would become 20).
            if re.fullmatch(r"[+-]?(?:\d+(?:/\d+|\.\d+)?)?[rst]", term):
                continue
            try:
                value += Fraction(term)
            except (ValueError, ZeroDivisionError):
                raise BCSError("Unsupported origin expression") from None
        shifts.append(str(value))
    return " ".join(basis) + " ; " + " ".join(shifts)


def matrix_fields(transform):
    """Convert BCS concise (P,p) notation to numeric 3x4 input fields.

    Each basis expression is a column of P, per BCS trmatrix.html.
    x1..x4, y1..y4, z1..z4 are the rows of (P,p).
    """
    normalized = normalize_transform(transform)
    basis, origin = normalized.split(";")
    columns = []
    for expr in basis.split():
        terms = re.findall(r"[+-]?[^+-]+", expr)
        if not terms or "".join(terms) != expr:
            raise BCSError("Malformed basis expression")
        col = [Fraction(0)] * 3
        for term in terms:
            if term == "0":
                continue
            m = re.fullmatch(r"([+-]?)(?:(\d+(?:/\d+|\.\d+)?))?([abc])(?:/(\d+))?", term)
            if m is None:
                raise BCSError("Unsupported basis expression: " + term)
            sign, coefficient, axis, divisor = m.groups()
            try:
                value = Fraction(coefficient or "1") / Fraction(divisor or "1")
            except (ValueError, ZeroDivisionError):
                raise BCSError("Invalid rational basis coefficient") from None
            col["abc".index(axis)] += -value if sign == "-" else value
        columns.append(col)
    det = sum(columns[0][i] * (columns[1][(i+1)%3]*columns[2][(i+2)%3]
              - columns[1][(i+2)%3]*columns[2][(i+1)%3]) for i in range(3))
    if det == 0:
        raise BCSError("Singular transformation matrix")
    shifts = origin.split()
    return {axis + str(j+1): str(columns[j][i]) if j < 3 else shifts[i]
            for i, axis in enumerate("xyz") for j in range(4)}


class BCSClient:
    def __init__(self, key, pause=2.0):
        import requests
        self.session = requests.Session()
        self.session.headers.update({"Authorization": "Bearer " + key})
        self.pause = pause

    def call(self, tool, inputs, response_format=None):
        import requests
        payload = {"tool": tool, "inputs": inputs}
        if response_format:
            payload["response_format"] = response_format
        try:
            response = self.session.post(SERVER, json=payload, timeout=(20, 300))
        except requests.RequestException as exc:
            raise BCSError("Network failure: " + type(exc).__name__) from None
        finally:
            time.sleep(self.pause)
        if response.status_code != 200:
            raise BCSError("HTTP " + str(response.status_code))
        try:
            return response.json()["result"]["output"]
        except (ValueError, KeyError, TypeError):
            raise BCSError("Unexpected BCS response envelope") from None

    def standard(self, cif):
        output = self.call("CIF2STANDARD", {
            "filename": "input.cif", "file_type": "application/octet-stream",
            "file_data": base64.b64encode(cif.read_bytes()).decode("ascii")
        }, "json")
        obj = json.loads(output) if isinstance(output, str) else output
        if not isinstance(obj, dict) or not {"BCS", "CIF", "SG_number"} <= obj.keys():
            raise BCSError("Unexpected CIF2STANDARD output")
        return obj

    def pseudo(self, stru, tolerance, candidate=None):
        # Explicit parameters, matching published API wrapper defaults.
        inputs = {"stru": stru.strip(), "maxdelta": str(tolerance),
                  "what": "mysuper" if candidate else "minsup",
                  "showindex": "no", "maxik": "1", "mysuper2": "221",
                  "angtol": "5", "origin": "yes", "polares": "0.4",
                  "trmat_abc": ""}
        for i, axis in enumerate("xyz"):
            for j in range(4):
                inputs[axis + str(j+1)] = str(int(i == j))
        if candidate:
            inputs.update(mysuper2=str(candidate["sg"]))
            inputs.update(matrix_fields(candidate["transform"]))
        html = self.call("PSEUDO", inputs)
        if not isinstance(html, str) or not html.strip():
            raise BCSError("Empty or non-HTML PSEUDO result")
        return html


def parse_candidates(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    title = soup.find(lambda tag: tag.name == "h3" and
                      "select minimal supergroups" in tag.get_text(" ", strip=True).lower())
    if title is None:
        raise BCSError("Unrecognized minimal-supergroup page")
    table = title.find_next("table")
    if table is None:
        raise BCSError("Missing minimal-supergroup table")
    out = []
    for tr in table.find_all("tr"):
        box = tr.find("input", attrs={"name": "cs"})
        if box is None:
            continue
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td", recursive=False)]
        # GSAS-II table: case, checkbox, symbol, number, index, ik, transform, cell, Wyckoff.
        if len(cells) < 9 or not cells[3].isdigit() or not cells[6]:
            raise BCSError("Unexpected candidate table schema")
        out.append({"case": str(box.get("value")), "symbol": cells[2], "sg": int(cells[3]),
                    "index": cells[4], "ik": cells[5], "transform": cells[6],
                    "lattice_valid": "comply" not in cells[7].lower(),
                    "wyckoff_valid": "invalid" not in cells[8].lower(),
                    "checked": box.has_attr("checked")})
    return out


def extract_ideal(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.find_all(string=re.compile(r"Idealized structure\s*\(supergroup setting", re.I)):
        pre = node.find_next("pre")
        if pre is not None:
            return pre.get_text().strip()
    return None


def structure_from_bcs(text):
    from pymatgen.core import Lattice, Structure
    lines = [s.split("#", 1)[0].strip() for s in text.splitlines()]
    lines = [s for s in lines if s]
    sg = int(lines[0])
    cell = [float(Fraction(x)) for x in lines[1].split()]
    n = int(lines[2])
    if len(cell) != 6 or len(lines) != n + 3 or not 1 <= sg <= 230:
        raise BCSError("Unrecognized idealized structure format")
    species, frac = [], []
    for line in lines[3:]:
        items = line.split()
        if len(items) != 6:
            raise BCSError("Unrecognized BCS atomic row")
        species.append(items[0])
        frac.append([float(Fraction(x)) for x in items[3:]])
    # BCS uses standard setting. Reconstruct symmetry equivalents, then check
    # actual space group and composition below; do not promote automatically.
    return sg, Structure.from_spacegroup(sg, Lattice.from_parameters(*cell), species, frac)


def run_one(client, src, dest, tolerance, symprec, max_candidates):
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    fingerprint = hashlib.sha256(src.read_bytes()).hexdigest()
    config = {"input_sha256": fingerprint, "maxdelta": tolerance, "symprec": symprec,
              "max_candidates": max_candidates, "search": "direct_minimal_supergroups", "protocol_version": 3}
    status_path = dest / "result.json"
    if status_path.exists():
        saved = json.loads(status_path.read_text(encoding="utf-8"))
        if saved.get("config") == config and saved.get("status") == "completed":
            return "cached"
    dest.mkdir(parents=True, exist_ok=True)
    result = {"config": config, "status": "incomplete", "candidates": [],
              "training_eligible": False}
    try:
        s = Structure.from_dict(json.loads(src.read_text(encoding="utf-8")))
        a = SpacegroupAnalyzer(s, symprec=symprec)
        result["input_sg"] = a.get_space_group_number()
        result["input_point_group"] = a.get_point_group_symbol()
        if result["input_point_group"] not in POLAR_POINT_GROUPS:
            result["status"] = "input_not_polar_at_symprec"
            return result["status"]
        # Use a symmetry-aware CIF, not the raw P1 export. Record both.
        input_cif = dest / "input.cif"
        CifWriter(s, symprec=symprec, refine_struct=True).write_file(str(input_cif))
        standard = client.standard(input_cif)
        write_json(dest / "standard.json", standard)
        (dest / "standard.cif").write_text(standard["CIF"], encoding="utf-8")
        (dest / "standard.txt").write_text(standard["BCS"], encoding="utf-8")
        if int(standard["SG_number"]) != result["input_sg"]:
            raise BCSError("CIF2STANDARD space group differs from detected input")
        result["low_symmetry_fixed_cell_only"] = result["input_sg"] <= 15
        html = client.pseudo(standard["BCS"], tolerance)
        (dest / "minsup.html").write_text(html, encoding="utf-8")
        candidates = parse_candidates(html)
        write_json(dest / "candidates.json", candidates)
        eligible = [c for c in candidates if c["lattice_valid"] and c["wyckoff_valid"]]
        result["truncated"] = len(eligible) > max_candidates
        for i, candidate in enumerate(eligible[:max_candidates], 1):
            entry = dict(candidate)
            entry["status"] = "unverified"
            result["candidates"].append(entry)
            name = "candidate_%03d_sg%03d" % (i, candidate["sg"])
            try:
                entry["submitted_transform"] = normalize_transform(candidate["transform"])
                entry["submitted_matrix_fields"] = matrix_fields(candidate["transform"])
                page = client.pseudo(standard["BCS"], tolerance, candidate)
                (dest / (name + ".html")).write_text(page, encoding="utf-8")
                ideal = extract_ideal(page)
                if ideal is None:
                    entry["status"] = ("over_tolerance" if ">tol" in page.replace("&gt;", ">")
                                       else "no_ideal_structure_unclassified")
                    if entry["status"] == "no_ideal_structure_unclassified":
                        from bs4 import BeautifulSoup
                        message = BeautifulSoup(page, "html.parser").get_text(" ", strip=True)
                        entry["response_preview"] = message[:300]
                        if "transformation matrix not properly defined" in message.lower():
                            entry["status"] = "error"
                            entry["error"] = "BCS rejected numeric transformation fields"
                        print(name, entry["status"], entry["response_preview"], flush=True)
                    continue
                (dest / (name + ".txt")).write_text(ideal, encoding="utf-8")
                sg, parent = structure_from_bcs(ideal)
                pa = SpacegroupAnalyzer(parent, symprec=symprec)
                entry.update(reported_sg=sg, measured_sg=pa.get_space_group_number(),
                             point_group=pa.get_point_group_symbol(),
                             same_reduced_composition=parent.composition.reduced_composition == s.composition.reduced_composition)
                parent.to(filename=str(dest / (name + ".cif")), fmt="cif")
                entry["structure"] = name + ".cif"
                entry["status"] = ("nonpolar_candidate_unverified" if
                    entry["same_reduced_composition"] and sg == candidate["sg"] == entry["measured_sg"]
                    and entry["point_group"] not in POLAR_POINT_GROUPS else "requires_review")
            except (BCSError, ValueError, TypeError, IndexError, KeyError) as exc:
                entry.update(status="error", error_type=type(exc).__name__)
                if isinstance(exc, BCSError):
                    entry["error"] = str(exc)
                    if str(exc) in ("HTTP 401", "HTTP 403", "HTTP 429"):
                        raise
        result["status"] = ("incomplete" if result["truncated"] or
                            any(x["status"] in ("error", "no_ideal_structure_unclassified") for x in result["candidates"])
                            else "completed")
        return result["status"]
    finally:
        write_json(status_path, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/raw"))
    p.add_argument("--source", choices=["smidt", "ricci", "zhang", "all"], default="ricci")
    p.add_argument("--mpid", help="Run one polar MP ID")
    p.add_argument("--maxdelta", type=float, nargs="+", default=[2.0])
    p.add_argument("--symprec", type=float, default=0.01)
    p.add_argument("--limit", type=int, default=1, help="Max distinct materials; 0 means all")
    p.add_argument("--max-candidates", type=int, default=30)
    p.add_argument("--pause", type=float, default=2.0)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if (not all(math.isfinite(x) and x > 0 for x in args.maxdelta)
        or not math.isfinite(args.symprec) or args.symprec <= 0
        or args.limit < 0 or args.max_candidates < 1
        or not math.isfinite(args.pause) or args.pause < 1):
        p.error("Invalid search settings; pause must be >=1 second")
    rows = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    selected = {}
    for r in rows:
        if r["partition"] == "excluded_overlap":
            continue
        if args.source != "all" and r["source"] != args.source:
            continue
        if args.mpid and r["polar_mpid"] != args.mpid:
            continue
        folder = material_dir(args.root, r)
        if (folder / "polar.json").exists():
            selected[folder] = r
    folders = list(selected)
    if args.limit:
        folders = folders[:args.limit]
    if not folders:
        p.error("No downloaded polar structures match selection")
    print("Selected materials:", len(folders), "tolerances:", args.maxdelta)
    if args.dry_run:
        for folder in folders:
            print(folder)
        return
    key = os.getenv("BCS_API_KEY") or getpass("BCS API key: ")
    if not key:
        p.error("BCS API key required")
    client = BCSClient(key, args.pause)
    errors = 0
    for folder in folders:
        for tol in args.maxdelta:
            dest = folder / "bcs" / ("tol_" + str(tol) + "_symprec_" + str(args.symprec))
            try:
                status = run_one(client, folder / "polar.json", dest, tol, args.symprec, args.max_candidates)
                print(folder.name, tol, status, flush=True)
                errors += status == "incomplete"
            except BCSError as exc:
                print(folder.name, tol, str(exc), flush=True)
                errors += 1
                if str(exc) in ("HTTP 401", "HTTP 403", "HTTP 429"):
                    raise SystemExit(2) from None
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                print(folder.name, tol, type(exc).__name__, flush=True)
                errors += 1
    if errors:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
