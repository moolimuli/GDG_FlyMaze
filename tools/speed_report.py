"""Show how fast each successful episode finished, from eval_map_files.py output.

Example:
    uv run python tools/speed_report.py artifacts/tc10_stress.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    for path in sys.argv[1:]:
        data = json.loads(Path(path).read_text())
        print(f"== {path}")
        print(f"{'agent':<9}{'map':<22}{'seed':>5}{'steps':>7}{'limit':>7}{'used':>7}")
        ratios: dict[str, list[float]] = {}
        for report in sorted(data["reports"], key=lambda r: (r["agent"], r["map_id"])):
            limit = int(json.loads(Path(report["map_file"]).read_text())["timeout_seconds"] * 10)
            for e in report["results"]:
                if not e["success"]:
                    continue
                ratio = e["steps"] / limit
                ratios.setdefault(report["agent"], []).append(ratio)
                print(f"{report['agent']:<9}{report['map_id']:<22}{e['seed']:>5}"
                      f"{e['steps']:>7}{limit:>7}{ratio:>7.0%}")
        for agent, values in ratios.items():
            values.sort()
            print(f"{agent}: {len(values)} successes, time used "
                  f"mean {sum(values) / len(values):.0%}, max {values[-1]:.0%}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
