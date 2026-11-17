#!/usr/bin/env python3
"""Read saved progress and file sizes without scanning interaction records."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def status(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    entries = manifest["categories"]
    states = dict(Counter(e["status"] for e in entries.values()))
    totals = {k: 0 for k in ("raw_interactions", "retained_users", "train_interactions", "train_items")}
    active = []
    for category, entry in entries.items():
        if entry["status"] == "completed":
            summary = json.loads((root / "categories" / category / "summary.json").read_text())
            for key in totals:
                totals[key] += summary[key]
        elif entry["status"] in ("downloading", "running"):
            detail = {"category": category, "phase": entry["status"]}
            parts = root / "raw" / (category + ".csv.gz.parts")
            partial = root / "raw" / (category + ".csv.gz.part")
            if parts.exists():
                files = [p for p in parts.iterdir() if p.is_file()]
                ends = [int(m.group(1)) for p in files if (m := re.match(r"\d+_\d+_(\d+)\.", p.name))]
                received = sum(p.stat().st_size for p in files if p.exists())
                detail["downloaded_range_bytes"] = received
                if ends:
                    planned = max(ends) + 1
                    detail["planned_source_bytes"] = planned
                    detail["download_fraction"] = min(1, received / planned)
            elif partial.exists():
                detail["downloaded_bytes"] = partial.stat().st_size
            active.append(detail)
    return {"states": states, "target_categories": len(entries), "active": active,
            "completed_category_totals": totals,
            "max_completed_worker_rss_gib": max((e.get("max_rss_kib", 0) for e in entries.values()), default=0) / 1024**2,
            "last_checkpoint": manifest["updated_at"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(status(args.root), indent=2))
