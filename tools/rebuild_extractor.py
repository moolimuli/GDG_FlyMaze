"""Give a trained student the current RelativeOdorExtractor without retraining.

Models trained with ``python -m flymaze.dagger`` carry their own copy of the extractor
class (it lived in ``__main__``, so cloudpickle saved its code inside the .zip). Fixing
``src/flymaze/dagger.py`` does not reach those models. This script keeps every learned
weight, swaps the extractor for the one in ``flymaze.dagger``, saves a new file and
checks the result.

Example:
    uv run python tools/rebuild_extractor.py models/candidates/tc07_seed0.zip \
        models/candidates/r02_tc07_seed0.zip
"""

from __future__ import annotations

import argparse

import torch
from stable_baselines3 import PPO

from flymaze.dagger import RelativeOdorExtractor

# front, left, right obstacle rays, left odor, right odor, forward and turn velocity
NORMAL = [1.0, 1.0, 1.0, 1.0e-4, 0.9e-4, 0.5, 0.0]  # usual odor: the fix changes nothing
FAINT = [1.0, 1.0, 1.0, 1.343e-14, 1.297e-14, 0.5, 0.0]  # map C start: true ratio 0.0174


def features(policy: torch.nn.Module, row: list[float]) -> torch.Tensor:
    with torch.no_grad():
        return policy.features_extractor(torch.tensor([row], dtype=torch.float32))[0, 7:]


def action(policy: torch.nn.Module, row: list[float]) -> torch.Tensor:
    with torch.no_grad():
        return policy._predict(torch.tensor([row], dtype=torch.float32), deterministic=True)[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="trained model .zip")
    parser.add_argument("target", help="new .zip to write")
    args = parser.parse_args()

    model = PPO.load(args.source, device="cpu")
    old_policy = model.policy
    kwargs = dict(model.policy_kwargs)
    kwargs["features_extractor_class"] = RelativeOdorExtractor
    new_policy = type(old_policy)(
        model.observation_space, model.action_space, model.lr_schedule, **kwargs
    )
    new_policy.load_state_dict(old_policy.state_dict())  # strict: every weight must match
    new_policy.set_training_mode(False)

    print(f"old extractor from: {type(old_policy.features_extractor).__module__}")
    print(f"old faint features: {features(old_policy, FAINT).tolist()}")
    print(f"new faint features: {features(new_policy, FAINT).tolist()}  (want about 0.348, 1.0)")
    same = torch.allclose(action(old_policy, NORMAL), action(new_policy, NORMAL), atol=1e-6)
    print(f"normal odor, same action as before: {same}  (want True)")
    if not same:
        print("STOP: the weights did not carry over; nothing was saved.")
        return 1

    model.policy = new_policy
    model.policy_kwargs = kwargs
    model.save(args.target)

    reloaded = PPO.load(args.target, device="cpu")
    print(f"saved {args.target}")
    print(f"reloaded extractor from: {type(reloaded.policy.features_extractor).__module__}"
          "  (want flymaze.dagger)")
    print(f"reloaded faint features: {features(reloaded.policy, FAINT).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
