"""Let a student drive; record what the teacher would do, and test reliance on velocity."""

import argparse
import csv

import numpy as np
from stable_baselines3 import PPO

from flymaze.dagger import make_teacher
from flymaze.env import FlyMazeEnv
from flymaze.ppo import SB3AgentAdapter

parser = argparse.ArgumentParser()
parser.add_argument("model_path")
parser.add_argument("map_id")
parser.add_argument("seed", type=int)
parser.add_argument("--teacher", choices=["relative", "smooth"], default="relative")
parser.add_argument("--gain", type=float, default=20.0)
parser.add_argument("--threshold", type=float, default=0.005)
parser.add_argument("--output", required=True)
args = parser.parse_args()

student = SB3AgentAdapter(PPO.load(args.model_path, device="cpu"))
teacher = make_teacher(args.teacher, args.gain, args.threshold)
env = FlyMazeEnv(args.map_id)
obs, info = env.reset(seed=args.seed)
rows = []
done = False
while not done:
    s = student.predict(obs)
    t = teacher.predict(obs)
    blind = obs.copy()
    blind[5:7] = 0.0
    s_blind = student.predict(blind)
    rows.append({
        "step": len(rows),
        "front": round(float(obs[0]), 3),
        "front_left": round(float(obs[1]), 3),
        "front_right": round(float(obs[2]), 3),
        "odor_left": f"{obs[3]:.3e}",
        "odor_right": f"{obs[4]:.3e}",
        "forward_velocity": round(float(obs[5]), 3),
        "turn_velocity": round(float(obs[6]), 3),
        "teacher_turn": round(float(t[1]), 3),
        "student_turn": round(float(s[1]), 3),
        "student_turn_no_velocity": round(float(s_blind[1]), 3),
        "teacher_forward": round(float(t[0]), 3),
        "student_forward": round(float(s[0]), 3),
    })
    obs, _, terminated, truncated, info = env.step(s)
    rows[-1]["wall_contact"] = info["wall_contact"]
    rows[-1]["route_left_mm"] = round(float(info["route_distance_mm"]), 1)
    done = terminated or truncated
env.close()

with open(args.output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

def col(name):
    return np.array([r[name] for r in rows], dtype=float)

def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")

tt, st, sb, tv = col("teacher_turn"), col("student_turn"), col("student_turn_no_velocity"), col("turn_velocity")
print(f"steps={len(rows)} success={info['success']} wall_steps={sum(r['wall_contact'] for r in rows)}")
print(f"mean |student - teacher| turn          = {np.mean(np.abs(st - tt)):.3f}")
print(f"mean |student - student(no velocity)|  = {np.mean(np.abs(st - sb)):.3f}   <- big = relies on velocity")
print(f"corr(student turn, turn velocity)      = {corr(st, tv):.2f}")
print(f"corr(student turn, teacher turn)       = {corr(st, tt):.2f}")
print(f"corr(teacher turn, turn velocity)      = {corr(tt, tv):.2f}")
print(f"turn std: teacher={tt.std():.3f} student={st.std():.3f}")
