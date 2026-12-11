import argparse
import numpy as np
from gymnasium import spaces
from flymaze import visualization
from flymaze.agents import StatelessRuleAgent
from flymaze.relative_odor_agent import RelativeOdorRuleAgent

parser = argparse.ArgumentParser()
parser.add_argument("map_id")
parser.add_argument("seed", type=int)
parser.add_argument("--expert", choices=["original", "relative"], default="relative")
parser.add_argument("--gain", type=float, default=20.0)
parser.add_argument("--threshold", type=float, default=0.01)
parser.add_argument("--speed", type=float, default=1.0)
args = parser.parse_args()

class ExpertModel:
    action_space = spaces.Box(np.array([0, -1], dtype=np.float32), np.array([1, 1], dtype=np.float32))
    def __init__(self):
        if args.expert == "original":
            self.expert = StatelessRuleAgent()
        else:
            self.expert = RelativeOdorRuleAgent(args.gain, args.threshold)
    def predict(self, obs, deterministic=True):
        return self.expert.predict(obs), None

class FakePPO:
    @staticmethod
    def load(*a, **k):
        return ExpertModel()

visualization.PPO = FakePPO
print(visualization.run_visual_review(
    map_id=args.map_id, seed=args.seed, model_path=f"{args.expert}_expert",
    playback_speed=args.speed, hold_seconds=5.0, persist=True,
    show_contacts=True, show_odor=True, odor_stride=4, odor_alpha=0.35,
))
