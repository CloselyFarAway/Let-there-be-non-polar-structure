"""Download raw structures only; no automatic labeling, alignment or training."""
import argparse
from collections import Counter
from getpass import getpass
import json
import os
from pathlib import Path
from .index import read_index

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def store_structure(prefix, fetch, export_poscar=False):
    """A flat filename prefix; JSON is the authoritative original structure."""
    from pymatgen.core import Structure
    cif = prefix.with_suffix(".cif")
    raw = prefix.with_suffix(".json")
    poscar = prefix.with_suffix(".vasp")
    if raw.exists() and cif.exists():
        if export_poscar and not poscar.exists():
            Structure.from_dict(json.loads(raw.read_text(encoding="utf-8"))).to(
                filename=str(poscar), fmt="poscar")
        return "cached"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    s = fetch()
    if s is None:
        # MP returns nothing for IDs that were removed or merged into another material.
        raise LookupError("No structure returned for this ID")
    if not s.is_ordered:
        raise ValueError("Disordered occupancy requires separate handling")
    s.to(filename=str(cif), fmt="cif")
    if export_poscar:
        s.to(filename=str(poscar), fmt="poscar")
    write_json(raw, s.as_dict())
    return "downloaded"


def material_dir(root, row):
    return root / row["partition"] / row["source"] / row["polar_mpid"]


def download(rows, root, mp, contrib=None, export_poscar=False):
    counts = Counter()
    for row in rows:
        seed = material_dir(root, row)
        jobs = [("polar_mp", row["polar_mpid"], "mp", seed / "polar", None)]
        if (row["parent_id"] or "").startswith("mp-"):
            ident = row["parent_id"]
            jobs.append(("parent_mp_candidate", ident, "mp", seed / "references" / ident, None))
        if row["partition"] == "development" and contrib is not None:
            for c in row["contributions"]:
                for sid in c["structure_ids"]:
                    jobs.append(("archive_candidate", sid, "mpcontribs",
                                 seed / "references" / ("archive_" + sid), c["id"]))
        results = []
        for role, ident, origin, prefix, cid in jobs:
            record = {"role": role, "id": ident, "provider": origin,
                      "contribution_id": cid}
            try:
                if origin == "mp":
                    fetch = lambda: mp.get_structure_by_material_id(ident, conventional_unit_cell=False)
                else:
                    fetch = lambda: contrib.get_structure(ident)
                status = store_structure(prefix, fetch, export_poscar)
                record.update(status=status, path=prefix.with_suffix(".cif").relative_to(root).as_posix(),
                              structure_json=prefix.with_suffix(".json").relative_to(root).as_posix())
            except Exception as exc:
                status = "error"
                record.update(status=status, error_type=type(exc).__name__)
            results.append(record)
            counts[status] += 1
        write_json(seed / ("seed_%04d.json" % row["excel_row"]),
                   {**row, "downloads": results, "pair_status": "unverified",
                    "training_eligible": False})
        print(row["seed_id"], ", ".join(r["status"] for r in results), flush=True)
    return counts

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--excel", required=True, type=Path)
    p.add_argument("--metadata-dir", type=Path, help="Directory of original Smidt/Ricci JSON exports")
    p.add_argument("--out", type=Path, default=Path("data/raw"))
    p.add_argument("--source", choices=["all","smidt","ricci","zhang"], default="all")
    p.add_argument("--limit", type=int, help="Maximum selected rows, after filtering")
    p.add_argument("--include-contribs", action="store_true", help="Retrieve archived candidate structures, not just MP")
    p.add_argument("--poscar", action="store_true", help="Also export VASP files; CIF and structure JSON are default")
    p.add_argument("--dry-run", action="store_true", help="Write manifest only, no API calls or key")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("--limit must be positive")
    if args.include_contribs and args.metadata_dir is None:
        p.error("--include-contribs requires --metadata-dir")
    rows = read_index(args.excel, args.metadata_dir)
    write_json(args.out / "manifest.json", rows)
    print("Index:", dict(Counter(r["source"] for r in rows)))
    print("Matched contribution rows:", dict(Counter(r["source"] for r in rows if r["contributions"])))
    selected = [r for r in rows if r["partition"] != "excluded_overlap" and
                (args.source == "all" or args.source == r["source"])]
    if args.limit is not None:
        selected = selected[:args.limit]
    print("Selected rows:", len(selected))
    if args.dry_run:
        return
    from mp_api.client import MPRester
    key = os.getenv("MP_API_KEY") or getpass("Materials Project API key: ")
    if not key:
        p.error("MP API key is required")
    contrib = None
    if args.include_contribs:
        from mpcontribs.client import Client
        contrib = Client(apikey=os.getenv("MPCONTRIBS_API_KEY") or key)
    with MPRester(key) as mp:
        counts = download(selected, args.out, mp, contrib, args.poscar)
    print("Results:", dict(counts))
    if counts["error"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
