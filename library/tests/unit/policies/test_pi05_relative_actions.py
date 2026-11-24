# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pi05 relative actions (action - state)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from physicalai.data.observation import ACTION, PREV_CHUNK_LEFT_OVER, STATE
from physicalai.policies.pi05.preprocessor import Pi05Postprocessor, Pi05Preprocessor
from physicalai.policies.pi05.relative_actions import (
    RELATIVE_MASK,
    shift_by_state,
    strip_relative_mask,
    with_relative_action_stats,
)

MASK = [True, True, False]


class _Columns(dict):
    """Stand-in for a HF dataset: column access plus ``with_format``."""

    def with_format(self, _: str) -> _Columns:
        return self


def test_shift_round_trip_keeps_excluded_dims_absolute() -> None:
    state = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    actions = torch.arange(15, dtype=torch.float32).reshape(1, 5, 3)

    relative = shift_by_state(actions, state, MASK, sign=-1)

    torch.testing.assert_close(relative[..., :2], actions[..., :2] - state[:, None, :2])
    torch.testing.assert_close(relative[..., 2], actions[..., 2])
    torch.testing.assert_close(shift_by_state(relative, state.unsqueeze(1), MASK, sign=1), actions)


def test_pre_and_postprocessor_round_trip() -> None:
    state = torch.tensor([[1.0, 2.0, 3.0]])
    actions = torch.randn(1, 4, 3)
    preprocessor = Pi05Preprocessor(max_action_dim=3, relative_mask=MASK)
    preprocessor._tokenize = lambda text: (torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.bool))  # noqa: SLF001

    batch = preprocessor({STATE: state, ACTION: actions, PREV_CHUNK_LEFT_OVER: actions})

    expected = shift_by_state(actions, state, MASK, sign=-1)
    torch.testing.assert_close(batch[ACTION], expected)
    torch.testing.assert_close(batch[PREV_CHUNK_LEFT_OVER], expected)
    restored = Pi05Postprocessor(relative_mask=MASK)({ACTION: batch[ACTION], STATE: state})[ACTION]
    torch.testing.assert_close(restored, actions)


def test_postprocessor_requires_state() -> None:
    with pytest.raises(ValueError, match="raw state"):
        Pi05Postprocessor(relative_mask=MASK)({ACTION: torch.zeros(1, 4, 3)})


@pytest.mark.parametrize(
    ("chunk_size", "joint_mean"),
    [(1, 1.0), (5, 10 / 6)],  # chunk 5 > episode length 3: chunks are cut at the episode end
)
def test_relative_stats_and_mask_from_dataset(chunk_size: int, joint_mean: float) -> None:
    # Two episodes of 3 frames; action = state + 1 on joints, gripper absolute at 5.
    state = np.zeros((6, 3), dtype=np.float32)
    state[:, 0] = np.arange(6)
    action = state + 1.0
    action[:, 2] = 5.0
    features = {
        ACTION: {"shape": (3,), "names": ["shoulder.pos", "elbow.pos", "gripper.pos"]},
        f"observation.{STATE}": {"shape": (3,)},
    }
    hf_dataset = _Columns({
        ACTION: action,
        f"observation.{STATE}": state,
        "episode_index": np.array([0, 0, 0, 1, 1, 1]),
    })
    dataset = SimpleNamespace(
        _lerobot_dataset=SimpleNamespace(meta=SimpleNamespace(features=features), hf_dataset=hf_dataset)
    )
    stats = {ACTION: {"name": ACTION, "shape": (3,), "mean": [0.0] * 3}, f"observation.{STATE}": {"mean": [0.0] * 3}}

    result = with_relative_action_stats(stats, dataset, chunk_size=chunk_size, exclude_joints=("gripper",))

    assert result[ACTION][RELATIVE_MASK] == [True, True, False]
    np.testing.assert_allclose(result[ACTION]["mean"], [joint_mean, 1.0, 5.0], atol=1e-5)
    assert RELATIVE_MASK not in strip_relative_mask(result[ACTION])
    assert stats[ACTION]["mean"] == [0.0] * 3  # input not mutated


def test_relative_stats_reject_non_lerobot_dataset() -> None:
    with pytest.raises(TypeError, match="LeRobot"):
        with_relative_action_stats({ACTION: {}}, SimpleNamespace(), chunk_size=1, exclude_joints=())


def test_export_adds_callback_and_strips_mask() -> None:
    from physicalai.policies.pi05 import Pi05

    policy = Pi05()
    policy._dataset_stats = {  # noqa: SLF001
        f"observation.{STATE}": {"name": f"observation.{STATE}", "shape": (3,), "mean": [0.0] * 3},
        ACTION: {"name": ACTION, "shape": (3,), "mean": [0.0] * 3, RELATIVE_MASK: MASK},
    }

    args = policy.extra_export_args

    for backend in ("onnx", "openvino", "executorch"):
        (callback,) = args[backend].callbacks_specs
        assert callback.type == "relative_actions"
        denormalize = args[backend].postprocessors_specs[0]
        assert RELATIVE_MASK not in denormalize.model_dump()["stats"][ACTION]
    assert args["torch"].callbacks_specs == []  # the torch artifact runs the policy postprocessor
