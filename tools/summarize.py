"""Summarize evaluation JSON files: python artifacts/summarize.py tb01 tb02 ..."""

import glob
import json
import sys

for prefix in sys.argv[1:]:
    files = sorted(glob.glob(f"artifacts/{prefix}_*.json"))
    if not files:
        print(f"{prefix}: no files")
        continue
    print(f"== {prefix}")
    print(f"{'map':<26}{'success':>9}{'steps':>8}{'left_mm':>9}{'wall':>6}{'fallen':>8}")
    total_success = total_episodes = 0
    for path in files:
        data = json.load(open(path))
        reports = data["reports"].values() if "reports" in data else [data]
        for report in reports:
            results = report["results"]
            success = sum(r["success"] for r in results)
            total_success += success
            total_episodes += len(results)
            print(
                f"{report['map_id']:<26}{success:>6}/{len(results):<2}"
                f"{sum(r['steps'] for r in results) / len(results):>8.0f}"
                f"{max(r['final_route_distance_mm'] for r in results):>9.1f}"
                f"{sum(r['wall_contact_steps'] for r in results):>6}"
                f"{sum(r['fallen'] for r in results):>8}"
            )
    print(f"{'TOTAL':<26}{total_success:>6}/{total_episodes}\n")
