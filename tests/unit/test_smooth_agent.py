import numpy as np
import pytest

from flymaze.relative_odor_agent import SmoothRelativeOdorAgent


def _obs(front: float, left: float, right: float, odor_left: float, odor_right: float):
    return np.asarray([front, left, right, odor_left, odor_right, 0.0, 0.0], dtype=np.float32)


def test_matches_free_steering_when_no_wall_is_near() -> None:
    action = SmoothRelativeOdorAgent().predict(_obs(1.0, 1.0, 1.0, 0.0105, 0.0100))
    relative = 0.0005 / 0.0205
    assert action[1] == pytest.approx(min(1.0, 20.0 * relative), rel=1e-3)
    assert action[0] == pytest.approx(1.0 - 0.5 * abs(action[1]), rel=1e-3)


def test_output_changes_smoothly_across_the_old_threshold() -> None:
    agent = SmoothRelativeOdorAgent()
    turns = [
        agent.predict(_obs(0.3, 0.5, 0.5, 1.0 + d, 1.0 - d))[1]
        for d in np.linspace(-0.006, 0.006, 61)
    ]
    assert max(abs(a - b) for a, b in zip(turns, turns[1:])) < 0.15


def test_turns_away_from_the_closer_wall_when_odor_is_balanced() -> None:
    agent = SmoothRelativeOdorAgent()
    assert agent.predict(_obs(0.2, 0.2, 0.8, 0.1, 0.1))[1] < -0.5
    assert agent.predict(_obs(0.2, 0.8, 0.2, 0.1, 0.1))[1] > 0.5


def test_strong_odor_wins_near_a_wall() -> None:
    agent = SmoothRelativeOdorAgent()
    assert agent.predict(_obs(0.2, 0.8, 0.2, 0.12, 0.10))[1] > 0.9


def test_actions_stay_inside_the_contract() -> None:
    agent = SmoothRelativeOdorAgent()
    rng = np.random.default_rng(0)
    for _ in range(500):
        obs = np.concatenate([rng.uniform(0, 1, 3), rng.uniform(0, 1, 2), [0.0, 0.0]])
        forward, turn = agent.predict(obs.astype(np.float32))
        assert 0.0 <= forward <= 1.0
        assert -1.0 <= turn <= 1.0
