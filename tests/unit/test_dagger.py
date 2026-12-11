import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch

from flymaze.dagger import LogOdorExtractor, build_parser, register_map_files


def _space() -> gym.spaces.Box:
    return gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)


def test_log_odor_extractor_changes_only_the_two_odor_inputs() -> None:
    extractor = LogOdorExtractor(_space())
    observation = torch.tensor([[0.5, 0.6, 0.7, 1.0, 1e-6, 0.2, -0.3]])
    features = extractor(observation)
    assert features.shape == (1, 7)
    torch.testing.assert_close(features[0, [0, 1, 2, 5, 6]], observation[0, [0, 1, 2, 5, 6]])
    assert features[0, 3].item() == pytest.approx(np.log10(1.0 + 1e-6) / 6.0, abs=1e-6)
    assert -1.01 < features[0, 4].item() < -0.9


def test_log_odor_turns_a_faint_ratio_into_a_visible_difference() -> None:
    extractor = LogOdorExtractor(_space())
    faint = torch.tensor([[1.0, 1.0, 1.0, 4.2e-5, 3.8e-5, 0.0, 0.0]])
    strong = torch.tensor([[1.0, 1.0, 1.0, 0.42, 0.38, 0.0, 0.0]])
    faint_gap = (extractor(faint)[0, 3] - extractor(faint)[0, 4]).item()
    strong_gap = (extractor(strong)[0, 3] - extractor(strong)[0, 4]).item()
    assert faint_gap > 0.005
    assert faint_gap == pytest.approx(strong_gap, rel=0.1)


def test_validation_maps_are_refused_as_training_data(tmp_path: Path) -> None:
    folder = tmp_path / "validation"
    folder.mkdir()
    path = folder / "custom_val_demo.json"
    path.write_text(json.dumps({
        "version": 1, "map_id": "custom_val_demo", "width": 3, "height": 3,
        "cell_size_mm": 10.0, "start": [0, 0], "food": [2, 0],
        "cells": [[0, 0], [1, 0], [2, 0]], "timeout_seconds": 5.0,
    }))
    with pytest.raises(ValueError, match="validation maps"):
        register_map_files([str(path)])


def test_parser_defaults() -> None:
    args = build_parser().parse_args(["--output-directory", "x", "--builtin-maps", "train_l_left"])
    assert args.rounds == 4
    assert args.log_odor is False
    assert args.threshold == pytest.approx(0.005)


def test_relative_odor_extractor_makes_a_faint_gap_visible() -> None:
    from flymaze.dagger import RelativeOdorExtractor

    extractor = RelativeOdorExtractor(_space())
    observation = torch.tensor([[1.0, 1.0, 1.0, 8.27e-4, 8.14e-4, 0.5, 0.0]])
    features = extractor(observation)
    assert features.shape == (1, 9)
    torch.testing.assert_close(features[:, :7], observation)
    relative = (8.27e-4 - 8.14e-4) / (8.27e-4 + 8.14e-4)
    assert features[0, 7].item() == pytest.approx(20 * relative, rel=1e-3)
    assert features[0, 8].item() == pytest.approx(1.0)


def test_relative_odor_extractor_ignores_an_antenna_reading_zero() -> None:
    from flymaze.dagger import RelativeOdorExtractor

    features = RelativeOdorExtractor(_space())(torch.tensor([[1.0, 1, 1, 0.0, 0.02, 0, 0]]))
    assert features[0, 7].item() == 0.0
    assert features[0, 8].item() == 0.0


def test_map_c_start_odor_relative_difference_is_not_squashed() -> None:
    from flymaze.dagger import RelativeOdorExtractor

    # Maps like custom_racec have start-area odors ~1e-14; with 1e-30 epsilon the
    # relative difference must come out near 0.0174, not ~0.00045 (1e-12 would give).
    left, right = 1.343e-14, 1.297e-14
    expected = (left - right) / (left + right)  # ≈ 0.01742
    obs = torch.tensor([[1.0, 1.0, 1.0, left, right, 0.0, 0.0]], dtype=torch.float32)
    features = RelativeOdorExtractor(_space())(obs)
    relative = features[0, 7].item() / 20.0
    assert abs(relative - expected) < 1e-3
