"""Memoryless expert that steers by the relative left/right odor difference."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class RelativeOdorRuleAgent:
    """Same rules as StatelessRuleAgent, but odor is compared as a ratio.

    The original expert uses the absolute difference ``odor_left - odor_right``.
    Far from the food that difference is tiny, so the expert cannot tell the
    direction. Here the difference is divided by the total, which stays usable
    along the whole route. Only the standard seven observations are used.
    """

    def __init__(
        self,
        relative_turn_gain: float = 20.0,
        obstacle_relative_threshold: float = 0.005,
        epsilon: float = 1e-12,
    ) -> None:
        self.relative_turn_gain = relative_turn_gain
        self.obstacle_relative_threshold = obstacle_relative_threshold
        self.epsilon = epsilon

    def relative_odor_difference(self, odor_left: float, odor_right: float) -> float:
        # Antennae are excluded from wall collision, so one can poke into a wall
        # and read exactly 0. A ratio would turn that into a full-strength (+/-1)
        # signal, so a reading of 0 on either side counts as "no odor information".
        if odor_left <= 0.0 or odor_right <= 0.0:
            return 0.0
        return (odor_left - odor_right) / (odor_left + odor_right + self.epsilon)

    def predict(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        values = np.asarray(observation, dtype=np.float64)
        if values.shape != (7,):
            raise ValueError("RelativeOdorRuleAgent requires the seven-dimensional observation")
        front, left_obstacle, right_obstacle, odor_left, odor_right, _, _ = values
        relative = self.relative_odor_difference(odor_left, odor_right)
        if min(front, left_obstacle, right_obstacle) < 1.0:
            if abs(relative) >= self.obstacle_relative_threshold:
                turn = 1.0 if relative > 0.0 else -1.0
            else:
                turn = -1.0 if left_obstacle < right_obstacle else 1.0
            return np.asarray([0.5, turn], dtype=np.float32)
        turn = float(np.clip(self.relative_turn_gain * relative, -1.0, 1.0))
        return np.asarray([1.0 - 0.5 * abs(turn), turn], dtype=np.float32)


class SmoothRelativeOdorAgent:
    """Continuous version of RelativeOdorRuleAgent, easier for a network to imitate.

    The rule experts switch between modes and output full turns (+1 / -1) as soon as a
    tiny odor difference crosses a threshold. Nearly identical observations can then
    get opposite labels, and a student trained with a mean-squared loss averages them
    into "no turn". Here every output changes smoothly with the observation:

    * odor steering: relative difference / odor_scale, clipped to [-1, 1]
    * wall steering: wall_gain * (left_ray - right_ray), clipped (turn away from the
      closer side), used in proportion to how weak the odor signal is
    * the two blend by how close the nearest obstacle is, instead of a hard switch
    """

    def __init__(
        self,
        free_turn_gain: float = 20.0,
        odor_scale: float = 0.005,
        wall_gain: float = 5.0,
        epsilon: float = 1e-12,
    ) -> None:
        self.free_turn_gain = free_turn_gain
        self.odor_scale = odor_scale
        self.wall_gain = wall_gain
        self.epsilon = epsilon

    def predict(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        values = np.asarray(observation, dtype=np.float64)
        if values.shape != (7,):
            raise ValueError("SmoothRelativeOdorAgent requires the seven-dimensional observation")
        front, left_obstacle, right_obstacle, odor_left, odor_right, _, _ = values
        if odor_left <= 0.0 or odor_right <= 0.0:
            relative = 0.0
        else:
            relative = (odor_left - odor_right) / (odor_left + odor_right + self.epsilon)
        free_turn = float(np.clip(self.free_turn_gain * relative, -1.0, 1.0))
        odor_turn = float(np.clip(relative / self.odor_scale, -1.0, 1.0))
        wall_turn = float(np.clip(self.wall_gain * (left_obstacle - right_obstacle), -1.0, 1.0))
        blocked_turn = odor_turn + (1.0 - abs(odor_turn)) * wall_turn
        nearest = float(np.clip(min(front, left_obstacle, right_obstacle), 0.0, 1.0))
        blocked = 1.0 - nearest
        turn = float(np.clip((1.0 - blocked) * free_turn + blocked * blocked_turn, -1.0, 1.0))
        forward = (1.0 - 0.5 * abs(turn)) * (0.5 + 0.5 * nearest)
        return np.asarray([forward, turn], dtype=np.float32)
