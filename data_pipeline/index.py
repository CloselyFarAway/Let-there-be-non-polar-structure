"""Curated workbook -> immutable row-level seed manifest; no network."""
import json
import re
from pathlib import Path

ID = r"(?:mp|mvc)-\d+"
SHEET = "Ferroelectric Database"

def read_index(workbook, metadata_dir=None):
    from openpyxl import load_workbook
    book = load_workbook(workbook, read_only=True, data_only=True)
<<<<<<< HEAD
    # "Smidt 2020: old -> new" applies to every row with the new ID;
    # "Smidt 2020 row N: old -> new" only to sheet row N (same pair in several rows).
    aliases, row_aliases = {}, {}
    for (note, *_) in book["Notes"].values:
        m = re.match(rf"(Smidt|Ricci) \d+(?: row (\d+))?: ({ID}) -> ({ID})", str(note))
        if m:
            source, rowno, old, new = m.groups()
            if rowno:
                row_aliases.setdefault((source.lower(), int(rowno), new), set()).add(old)
            else:
                aliases.setdefault((source.lower(), new), set()).add(old)
=======
    aliases = {}
    row_aliases = {}
    for (note, *_) in book["Notes"].values:
        m = re.match(rf"(Smidt|Ricci) \d+(?: row (\d+))?: ({ID}) -> ({ID})(.*)", str(note))
        if not m:
            continue
        source, sheet_row, old, new, description = m.groups()
        source = source.lower()
        # Nonpolar must be tested before polar (it contains the same suffix).
        role = "parent" if re.search(r"\bnonpolar\b", description.split(";", 1)[0], re.I) and not re.search(r":\s*polar\b", description, re.I) else "polar"
        if sheet_row:
            row_aliases.setdefault((source, int(sheet_row), role, new), set()).add(old)
        else:
            aliases.setdefault((source, role, new), set()).add(old)

    def history(source, role, current, rowno):
        if current is None:
            return []
        # A row-specific replacement identifies the archived record, not
        # every record that now has the same current ID.
        explicit = row_aliases.get((source, rowno, role, current))
        if explicit:
            return sorted(explicit)
        return sorted({current} | aliases.get((source, role, current), set()))
>>>>>>> f48297c613a5ceb851371b25b28642533bf7cf3e
    records = {}
    if metadata_dir:
        for path in sorted(Path(metadata_dir).glob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(payload, list):
                continue
            for r in payload:
                if isinstance(r, dict) and r.get("project") in ("ferroelectrics", "ferroelectrics_ext") and r.get("id"):
                    records[r["id"]] = r
    out = []
    values = iter(book[SHEET].values)
    header = next(values)
    if tuple(header[:4]) != ("Source", "MP ID(nonpolar mpid)", "Formula", "Space Group (polar → nonpolar)"):
        raise ValueError("Unexpected workbook header")
    for rowno, row in enumerate(values, 2):
        if not any(x is not None for x in row):
            continue
        source = str(row[0]).split()[0].lower()
        if source not in ("smidt", "ricci", "zhang"):
            raise ValueError(f"Unknown source at row {rowno}")
        ids = re.findall(ID, str(row[1]))
        if not 1 <= len(ids) <= 2 or not ids[0].startswith("mp-"):
            raise ValueError(f"Invalid MP ID at row {rowno}")
        polar = ids[0]
        parent = ids[1] if len(ids) == 2 else None
<<<<<<< HEAD
        def history(mpid):
            """All IDs this row's entry has had, and the subset used to find its archive record.

            A row-specific note means the current ID belongs to another row's record,
            so that row is matched by its old ID(s) only."""
            own = row_aliases.get((source, rowno, mpid), set())
            ids = {mpid} | aliases.get((source, mpid), set()) | own
            return sorted(ids), (own or ids)
        historical, match_polar = history(polar)
        # Notes also map merged/removed nonpolar IDs; the archive keeps the old ones.
        historical_parent, match_parent = history(parent) if parent else ([], set())
=======
        historical = history(source, "polar", polar, rowno)
        historical_parent = history(source, "parent", parent, rowno)
>>>>>>> f48297c613a5ceb851371b25b28642533bf7cf3e
        matches = []
        for r in records.values():
            if source == "ricci" and r["project"] == "ferroelectrics_ext" and r.get("identifier") in match_polar:
                matches.append(r)
            if source == "smidt" and r["project"] == "ferroelectrics":
                d = r.get("data", {})
<<<<<<< HEAD
                if d.get("polar", {}).get("mpid") in match_polar and d.get("nonpolar", {}).get("mpid") in match_parent:
=======
                if d.get("polar", {}).get("mpid") in historical and d.get("nonpolar", {}).get("mpid") in historical_parent:
>>>>>>> f48297c613a5ceb851371b25b28642533bf7cf3e
                    matches.append(r)
        out.append({"seed_id": f"{source}_{rowno:04d}_{polar}",
                    "source": source, "source_label": row[0], "excel_row": rowno,
                    "partition": "external_test" if source == "zhang" else "development",
                    "polar_mpid": polar, "historical_polar_ids": historical,
<<<<<<< HEAD
                    "parent_id": parent, "historical_parent_ids": historical_parent,
                    "formula": row[2], "reported_space_groups": row[3],
=======
                    "parent_id": parent, "historical_parent_ids": historical_parent, "formula": row[2], "reported_space_groups": row[3],
>>>>>>> f48297c613a5ceb851371b25b28642533bf7cf3e
                    "contributions": [{"id": r["id"], "identifier": r.get("identifier"),
                                       "structure_ids": [s["id"] for s in r.get("structures", []) if s.get("id")],
                                       "metadata": r.get("data", {})} for r in sorted(matches, key=lambda r:r["id"])]})
    book.close()
    # Protect external test IDs even if a future workbook contains duplicates.
    external = {r["polar_mpid"] for r in out if r["partition"] == "external_test"}
    for r in out:
        if r["partition"] == "development" and r["polar_mpid"] in external:
            r["partition"] = "excluded_overlap"
    return out
