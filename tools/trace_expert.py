"""Record every step of one expert episode to a CSV file."""

import argparse
import csv

from flymaze.agents import StatelessRuleAgent
from flymaze.env import FlyMazeEnv
from flymaze.relative_odor_agent import RelativeOdorRuleAgent

parser = argparse.ArgumentParser()
parser.add_argument("map_id")
parser.add_argument("seed", type=int)
parser.add_argument("--expert", choices=["original", "relative"], default="relative")
parser.add_argument("--gain", type=float, default=20.0)
parser.add_argument("--threshold", type=float, default=0.01)
parser.add_argument("--output", required=True)
args = parser.parse_args()

agent = (
    StatelessRuleAgent()
    if args.expert == "original"
    else RelativeOdorRuleAgent(args.gain, args.threshold)
)
env = FlyMazeEnv(args.map_id)
obs, info = env.reset(seed=args.seed)
rows = []
done = False
step = 0
while not done:
    action = agent.predict(obs)
    blocked = bool(min(obs[0], obs[1], obs[2]) < 1.0)
    odor_sum = float(obs[3] + obs[4])
    relative = float((obs[3] - obs[4]) / odor_sum) if odor_sum > 0 else 0.0
    next_obs, reward, terminated, truncated, info = env.step(action)
    x, y = env._previous_state.thorax_position[:2]
    rows.append({
        "step": step,
        "x_mm": round(float(x), 2),
        "y_mm": round(float(y), 2),
        "route_left_mm": round(float(info["route_distance_mm"]), 2),
        "front": round(float(obs[0]), 3),
        "front_left": round(float(obs[1]), 3),
        "front_right": round(float(obs[2]), 3),
        "odor_left": f"{obs[3]:.3e}",
        "odor_right": f"{obs[4]:.3e}",
        "relative": round(relative, 4),
        "mode": "obstacle" if blocked else "odor",
        "forward_cmd": round(float(action[0]), 3),
        "turn_cmd": round(float(action[1]), 3),
        "wall_contact": info["wall_contact"],
        "up_z": round(float(info["up_z"]), 3),
    })
    obs = next_obs
    done = terminated or truncated
    step += 1
env.close()

with open(args.output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"{len(rows)} steps -> {args.output}; success={info['success']} fallen={info['fallen']}")
