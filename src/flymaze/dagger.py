"""Stage C: behavior cloning + DAgger students for FlyMaze.

The student is an ordinary SB3 PPO policy saved as ``.zip``, so ``evaluate-ppo`` and
``visualize-ppo`` work on it unchanged. Validation maps are refused as training data.

Usage (one round of BC, then DAgger rounds; every round is saved):
    uv run python -m flymaze.dagger \\
        --map-files maps/training/*.json maps/custom_race_a.json \\
        --builtin-maps train_l_left train_l_right validation_s_turn_complex \\
        --demo-seeds 0 1 2 --rounds 4 --output-directory artifacts/tc03-dagger
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from numpy.typing import NDArray
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from flymaze.env import FlyMazeEnv
from flymaze.multitask import _fit_behavior_policy, public_to_symmetric_action
from flymaze.ppo import SB3AgentAdapter, SymmetricPPOActionWrapper
from flymaze.relative_odor_agent import RelativeOdorRuleAgent, SmoothRelativeOdorAgent

ODOR_FLOOR = 1e-6
ODOR_INDICES = (3, 4)


class LogOdorExtractor(BaseFeaturesExtractor):
    """Inside the brain only: odor -> log10(odor + 1e-6) / 6, roughly in [-1, 0].

    The environment's seven observations are unchanged; this only lets the network
    see ratios between faint odors as differences.
    """

    def __init__(self, observation_space: gym.spaces.Box) -> None:
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        features = observations.clone()
        for index in ODOR_INDICES:
            odor = torch.clamp(observations[:, index], min=0.0)
            features[:, index] = torch.log10(odor + ODOR_FLOOR) / 6.0
        return features


class RelativeOdorExtractor(BaseFeaturesExtractor):
    """Inside the brain only: append the left/right odor ratio as two extra features.

    Raw odor values are tiny (often ~1e-3) and the left/right gap is ~1e-5, which a
    small network cannot see. The relative difference (L - R) / (L + R) is the signal
    the teacher (and NeuroMechFly's odor taxis) steers by, so it is given directly:
      feature 8 = clip(20  * relative, -1, 1)   # gentle steering in open corridors
      feature 9 = clip(200 * relative, -1, 1)   # decisive side choice near walls
    The environment's seven observations are unchanged and still passed through.
    """

    def __init__(self, observation_space: gym.spaces.Box) -> None:
        super().__init__(observation_space, features_dim=int(observation_space.shape[0]) + 2)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        left = observations[:, ODOR_INDICES[0]]
        right = observations[:, ODOR_INDICES[1]]
        valid = (left > 0.0) & (right > 0.0)
        relative = torch.where(
            valid, (left - right) / (left + right + 1e-12), torch.zeros_like(left)
        )
        extra = torch.stack(
            [torch.clamp(20.0 * relative, -1.0, 1.0), torch.clamp(200.0 * relative, -1.0, 1.0)],
            dim=1,
        )
        return torch.cat([observations, extra], dim=1)


def register_map_files(paths: Sequence[str]) -> list[str]:
    """Add custom JSON maps to the FlyMaze registry of this process."""

    from flymaze.custom_map_runtime import make_map_definition
    from flymaze.custom_maps import read_grid_map
    from flymaze.maps import MAPS

    ids = []
    for raw_path in paths:
        path = Path(raw_path).resolve(strict=True)
        spec = read_grid_map(path)
        if "validation" in path.parts or spec.map_id.startswith("custom_val_"):
            raise ValueError(f"validation maps must never be used for training: {path}")
        MAPS[spec.map_id] = make_map_definition(spec)
        ids.append(spec.map_id)
    return ids


def _worker_init(map_files: Sequence[str]) -> None:
    torch.set_num_threads(1)
    register_map_files(map_files)


@dataclass(frozen=True, slots=True)
class EpisodeTask:
    map_id: str
    seed: int
    beta: float
    model_path: str | None
    gain: float
    threshold: float
    teacher: str = "relative"


def make_teacher(
    name: str, gain: float, threshold: float
) -> RelativeOdorRuleAgent | SmoothRelativeOdorAgent:
    if name == "relative":
        return RelativeOdorRuleAgent(gain, threshold)
    if name == "smooth":
        return SmoothRelativeOdorAgent(free_turn_gain=gain, odor_scale=threshold)
    raise ValueError(f"unknown teacher: {name}")


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    map_id: str
    seed: int
    beta: float
    steps: int
    success: bool
    fallen: bool


def run_labeled_episode(
    task: EpisodeTask,
) -> tuple[NDArray[np.float32], NDArray[np.float32], EpisodeSummary]:
    """Roll out a teacher/student mixture; label every visited state with the teacher."""

    teacher = make_teacher(task.teacher, task.gain, task.threshold)
    student = (
        SB3AgentAdapter(PPO.load(task.model_path, device="cpu")) if task.model_path else None
    )
    rng = np.random.default_rng(task.seed + 7919)
    env = FlyMazeEnv(task.map_id)
    observations: list[NDArray[np.float32]] = []
    labels: list[NDArray[np.float32]] = []
    try:
        observation, info = env.reset(seed=task.seed)
        done = False
        while not done:
            teacher_action = teacher.predict(observation)
            observations.append(observation.copy())
            labels.append(public_to_symmetric_action(teacher_action))
            use_teacher = student is None or rng.random() < task.beta
            action = teacher_action if use_teacher else student.predict(observation)
            observation, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    finally:
        env.close()
    summary = EpisodeSummary(
        task.map_id,
        task.seed,
        task.beta,
        len(observations),
        bool(info.get("success", False)),
        bool(info.get("fallen", False)),
    )
    return np.asarray(observations), np.asarray(labels), summary


def make_student(
    log_odor: bool, network: Sequence[int], learning_rate: float, seed: int,
    relative_odor: bool = False,
) -> PPO:
    if log_odor and relative_odor:
        raise ValueError("choose at most one of --log-odor and --relative-odor")
    policy_kwargs: dict[str, object] = {"net_arch": list(network)}
    if log_odor:
        policy_kwargs["features_extractor_class"] = LogOdorExtractor
    if relative_odor:
        policy_kwargs["features_extractor_class"] = RelativeOdorExtractor
    env = SymmetricPPOActionWrapper(FlyMazeEnv("train_l_left"))
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device="cpu",
        verbose=0,
    )


def _collect(
    tasks: list[EpisodeTask], map_files: Sequence[str], workers: int
) -> tuple[NDArray[np.float32], NDArray[np.float32], list[EpisodeSummary]]:
    context = get_context("forkserver")
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_worker_init, initargs=(map_files,)
    ) as pool:
        results = list(pool.map(run_labeled_episode, tasks))
    observations = np.concatenate([r[0] for r in results])
    labels = np.concatenate([r[1] for r in results])
    return observations, labels, [r[2] for r in results]


def _round_report(summaries: list[EpisodeSummary]) -> dict[str, object]:
    return {
        "episodes": len(summaries),
        "success": sum(s.success for s in summaries),
        "fallen": sum(s.fallen for s in summaries),
        "failed": [f"{s.map_id}:{s.seed}" for s in summaries if not s.success],
    }


def train_dagger(args: argparse.Namespace) -> dict[str, object]:
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    custom_ids = register_map_files(args.map_files)
    map_ids = [*custom_ids, *args.builtin_maps]
    student = make_student(
        args.log_odor, args.network, args.learning_rate, args.seed, args.relative_odor
    )
    report: dict[str, object] = {"config": vars(args), "map_ids": map_ids, "rounds": []}
    rounds: list[dict[str, object]] = report["rounds"]  # type: ignore[assignment]

    start = time.time()
    tasks = [
        EpisodeTask(m, s, 1.0, None, args.gain, args.threshold, args.teacher)
        for m in map_ids
        for s in args.demo_seeds
    ]
    observations, labels, summaries = _collect(tasks, args.map_files, args.workers)
    losses = _fit_behavior_policy(
        student, observations, labels,
        epochs=args.bc_epochs, batch_size=args.batch_size, seed=args.seed,
    )
    model_path = output / "student_round0.zip"
    student.save(model_path)
    rounds.append({
        "round": 0, "kind": "teacher demonstrations (behavior cloning)",
        "dataset_size": len(observations), "loss_final": losses[-1],
        "rollouts": _round_report(summaries), "model": str(model_path),
        "elapsed_s": round(time.time() - start),
    })
    print(json.dumps(rounds[-1], ensure_ascii=False), flush=True)

    for round_index in range(1, args.rounds + 1):
        beta = args.beta_decay**round_index
        tasks = [
            EpisodeTask(
                m, 1000 * round_index + s, beta, str(model_path),
                args.gain, args.threshold, args.teacher,
            )
            for m in map_ids
            for s in range(args.dagger_seeds_per_round)
        ]
        new_observations, new_labels, summaries = _collect(tasks, args.map_files, args.workers)
        observations = np.concatenate([observations, new_observations])
        labels = np.concatenate([labels, new_labels])
        losses = _fit_behavior_policy(
            student, observations, labels,
            epochs=args.round_epochs, batch_size=args.batch_size, seed=args.seed + round_index,
        )
        model_path = output / f"student_round{round_index}.zip"
        student.save(model_path)
        rounds.append({
            "round": round_index, "kind": "DAgger", "beta": beta,
            "dataset_size": len(observations), "loss_final": losses[-1],
            "student_rollouts_before_update": _round_report(summaries),
            "model": str(model_path), "elapsed_s": round(time.time() - start),
        })
        print(json.dumps(rounds[-1], ensure_ascii=False), flush=True)

    (output / "dagger_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Behavior cloning + DAgger (stage C)")
    parser.add_argument("--map-files", nargs="*", default=[])
    parser.add_argument("--builtin-maps", nargs="*", default=[])
    parser.add_argument("--demo-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rounds", type=int, default=4, help="DAgger rounds; 0 = BC only")
    parser.add_argument("--dagger-seeds-per-round", type=int, default=1)
    parser.add_argument("--beta-decay", type=float, default=0.5)
    parser.add_argument("--bc-epochs", type=int, default=200)
    parser.add_argument("--round-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--network", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--log-odor", action="store_true")
    parser.add_argument("--relative-odor", action="store_true",
                        help="add the left/right odor ratio as network inputs")
    parser.add_argument("--teacher", choices=["relative", "smooth"], default="relative",
                        help="smooth: continuous turns, easier to imitate")
    parser.add_argument("--gain", type=float, default=20.0)
    parser.add_argument("--threshold", type=float, default=0.005)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-directory", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.rounds < 0 or not math.isfinite(args.beta_decay):
        raise SystemExit("invalid --rounds or --beta-decay")
    if not args.map_files and not args.builtin_maps:
        raise SystemExit("give at least one training map")
    train_dagger(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
