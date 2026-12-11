"""Evaluate a rule expert on several maps and print a compact table."""

import argparse
import json

from flymaze.agents import StatelessRuleAgent
from flymaze.evaluation import evaluate_agent
from flymaze.relative_odor_agent import RelativeOdorRuleAgent, SmoothRelativeOdorAgent

parser = argparse.ArgumentParser()
parser.add_argument("--expert", choices=["original", "relative", "smooth"], default="relative")
parser.add_argument("--gain", type=float, default=20.0)
parser.add_argument("--threshold", type=float, default=0.005)
parser.add_argument("--maps", nargs="+", default=["custom_race_a"])
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--output")
args = parser.parse_args()

if args.expert == "original":
    agent = StatelessRuleAgent()
elif args.expert == "smooth":
    agent = SmoothRelativeOdorAgent(free_turn_gain=args.gain, odor_scale=args.threshold)
else:
    agent = RelativeOdorRuleAgent(args.gain, args.threshold)

print(f"expert={args.expert} gain={args.gain} threshold={args.threshold}")
print(f"{'map':<28}{'seed':>5}{'success':>9}{'steps':>7}{'left_mm':>9}{'wall':>6}{'fallen':>8}")
reports = {}
for map_id in args.maps:
    report = evaluate_agent(map_id, agent, tuple(args.seeds))
    reports[map_id] = report
    for r in report["results"]:
        print(
            f"{map_id:<28}{r['seed']:>5}{str(r['success']):>9}{r['steps']:>7}"
            f"{r['final_route_distance_mm']:>9.1f}{r['wall_contact_steps']:>6}{str(r['fallen']):>8}"
        )
    print(f"{map_id:<28} success {report['success_count']}/{report['episode_count']}")

if args.output:
    with open(args.output, "w") as f:
        json.dump({"args": vars(args), "reports": reports}, f, indent=2)
