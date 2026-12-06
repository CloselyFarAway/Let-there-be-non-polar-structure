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

def store_structure(directory, fetch, provenance):
    # structure.json is the completion marker; preserve the original site order.
    if all((directory / p).exists() for p in ("structure.json", "structure.cif", "POSCAR", "provenance.json")):
        return "cached"
    directory.mkdir(parents=True, exist_ok=True)
    s = fetch()
    if not s.is_ordered:
        raise ValueError("Disordered occupancy requires separate handling")
    s.to(filename=str(directory / "structure.cif"), fmt="cif")
    s.to(filename=str(directory / "POSCAR"), fmt="poscar")
    write_json(directory / "provenance.json", provenance)
    write_json(directory / "structure.json", s.as_dict())
    return "downloaded"

def download(rows, root, mp, contrib=None):
    counts = Counter()
    for row in rows:
        seed = root / row["partition"] / row["seed_id"]
        jobs = [("polar_mp", row["polar_mpid"], "mp")]
        if (row["parent_id"] or "").startswith("mp-"):
            jobs.append(("parent_mp_candidate", row["parent_id"], "mp"))
        if row["partition"] == "development" and contrib is not None:
            for c in row["contributions"]:
                for sid in c["structure_ids"]:
                    jobs.append((f"contrib/{c['id']}/{sid}", sid, "mpcontribs"))
        results = []
        for role, ident, origin in jobs:
            try:
                if origin == "mp":
                    fetch = lambda: mp.get_structure_by_material_id(ident, conventional_unit_cell=False)
                else:
                    fetch = lambda: contrib.get_structure(ident)
                # Cache by provider/id globally, avoid duplicate API calls for repeated pairs.
                status = store_structure(root / "structures" / origin / ident, fetch,
                                         {"provider": origin, "id": ident})
                results.append({"role": role, "id": ident, "provider": origin, "status": status,
                                "path": f"structures/{origin}/{ident}"})
            except Exception as exc:
                # Do not log exception strings which may contain credentials.
                status = "error"
                results.append({"role": role, "id": ident, "provider": origin, "status": status,
                                "error_type": type(exc).__name__})
            counts[status] += 1
        write_json(seed / "record.json", {**row, "downloads": results,
                   "pair_status": "unverified", "training_eligible": False})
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
        counts = download(selected, args.out, mp, contrib)
    print("Results:", dict(counts))
    if counts["error"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
