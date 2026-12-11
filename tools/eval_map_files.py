"""Evaluate the teacher and/or a trained model on a folder of custom map JSON files.

Example:
    uv run python tools/eval_map_files.py --maps maps/stress/*.json \
        --model models/candidates/tc07_seed0.zip --teacher --seeds 0 \
        --workers 4 --output artifacts/tc10_stress.json

Evaluation only: nothing here trains or changes a model.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _run(agent_name: str, map_file: str, model_path: str | None, seeds: list[int]) -> dict:
    from flymaze.custom_map_runtime import make_map_definition
    from flymaze.custom_maps import read_grid_map
    from flymaze.evaluation import evaluate_agent
    from flymaze.maps import MAPS

    spec = read_grid_map(Path(map_file))
    MAPS[spec.map_id] = make_map_definition(spec)

    if agent_name == "teacher":
        from flymaze.relative_odor_agent import RelativeOdorRuleAgent

        agent = RelativeOdorRuleAgent(20.0, 0.005)
    else:
        import flymaze.dagger  # noqa: F401  (defines RelativeOdorExtractor for loading)
        from stable_baselines3 import PPO

        from flymaze.ppo import SB3AgentAdapter

        agent = SB3AgentAdapter(PPO.load(model_path, device="cpu"))

    report = evaluate_agent(spec.map_id, agent, tuple(seeds))
    report["agent"] = agent_name
    report["map_file"] = map_file
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", nargs="+", required=True, help="map JSON files")
    parser.add_argument("--model", help="trained model .zip (the student)")
    parser.add_argument("--teacher", action="store_true", help="also run the relative-odor teacher")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    agents = (["teacher"] if args.teacher else []) + (["student"] if args.model else [])
    if not agents:
        parser.error("give --model and/or --teacher")

    jobs = [(a, m) for m in sorted(args.maps) for a in agents]
    reports = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        futures = [pool.submit(_run, a, m, args.model, args.seeds) for a, m in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            r = future.result()
            reports.append(r)
            print(f"[{done}/{len(jobs)}] {r['agent']:<8}{r['map_id']:<22}"
                  f"{r['success_count']}/{r['episode_count']}", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps({"args": vars(args), "reports": reports}, indent=2))

    print()
    for agent in agents:
        mine = [r for r in reports if r["agent"] == agent]
        ok = sum(r["success_count"] for r in mine)
        total = sum(r["episode_count"] for r in mine)
        print(f"{agent:<8} {ok}/{total}")
        for r in sorted(mine, key=lambda r: r["map_id"]):
            for e in r["results"]:
                if not e["success"]:
                    print(f"   FAIL {r['map_id']} seed {e['seed']}: steps {e['steps']}, "
                          f"left {e['final_route_distance_mm']:.0f} mm, "
                          f"wall {e['wall_contact_steps']}, fallen {e['fallen']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
