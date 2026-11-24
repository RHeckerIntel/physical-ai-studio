# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Relative actions for Pi05: the model learns ``action - state`` per masked dimension.

Mirrors OpenPI ``DeltaActions``/``AbsoluteActions`` and lerobot ``use_relative_actions``:
raw → relative → normalize → model → denormalize → absolute. The mask is stored in
the action stats under ``RELATIVE_MASK`` so it travels with checkpoints and exports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from physicalai.data.observation import ACTION, STATE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai.data import Dataset

RELATIVE_MASK = "relative_mask"
_STAT_KEYS = ("mean", "std", "min", "max", "q01", "q99")
_NDIM_WITH_TEMPORAL = 3


def shift_by_state(actions: torch.Tensor, state: torch.Tensor, mask: Sequence[bool], *, sign: float) -> torch.Tensor:
    """Add ``sign * state`` to the masked leading action dims.

    Args:
        actions: ``(B, T, D)`` or ``(B, D)`` actions.
        state: ``(B, S)`` or ``(B, n_obs, S)`` raw state; the last frame is used.
        mask: Per leading action dim, whether it is relative.
        sign: ``-1`` for absolute → relative, ``+1`` for relative → absolute.

    Returns:
        A shifted copy of ``actions``.
    """
    if state.ndim == _NDIM_WITH_TEMPORAL:
        state = state[:, -1, :]
    n = len(mask)
    mask_t = torch.tensor(mask, dtype=actions.dtype, device=actions.device)
    offset = state[..., :n].to(device=actions.device, dtype=actions.dtype) * mask_t
    if actions.ndim == _NDIM_WITH_TEMPORAL:
        offset = offset.unsqueeze(-2)
    actions = actions.clone()
    actions[..., :n] += sign * offset
    return actions


def strip_relative_mask(stat: dict[str, Any]) -> dict[str, Any]:
    """Return ``stat`` without the relative mask (runtime normalizers expect only stats).

    Returns:
        A copy of ``stat`` without ``RELATIVE_MASK``.
    """
    return {k: v for k, v in stat.items() if k != RELATIVE_MASK}


def with_relative_action_stats(
    stats: dict[str, dict[str, Any]],
    dataset: Dataset,
    chunk_size: int,
    exclude_joints: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Replace the action stats with stats over relative chunks and attach the mask.

    Args:
        stats: Dataset stats as returned by ``Dataset.stats``.
        dataset: The training dataset; must be LeRobot-backed.
        chunk_size: Action chunk length the stats are computed over.
        exclude_joints: Action names kept absolute.

    Returns:
        A copy of ``stats`` whose ``action`` entry holds relative stats and ``RELATIVE_MASK``.

    Raises:
        TypeError: If the dataset is not LeRobot-backed.
        ValueError: If the state is narrower than the action.
    """
    from lerobot.datasets.compute_stats import RunningQuantileStats  # noqa: PLC0415
    from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep  # noqa: PLC0415

    lerobot_dataset = getattr(dataset, "_lerobot_dataset", None)
    if lerobot_dataset is None:
        msg = f"use_relative_actions needs a LeRobot-backed dataset, got {type(dataset).__name__}"
        raise TypeError(msg)

    features = lerobot_dataset.meta.features
    action_dim = features[ACTION]["shape"][0]
    state_dim = features[f"observation.{STATE}"]["shape"][0]
    if state_dim < action_dim:
        msg = f"use_relative_actions needs state dim ({state_dim}) >= action dim ({action_dim})"
        raise ValueError(msg)

    # Same name matching as lerobot so masks agree with lerobot-trained checkpoints.
    mask = RelativeActionsProcessorStep(  # noqa: SLF001
        enabled=True,
        exclude_joints=list(exclude_joints),
        action_names=features[ACTION].get("names"),
    )._build_mask(action_dim)
    mask_arr = np.asarray(mask, dtype=np.float32)

    hf_dataset = lerobot_dataset.hf_dataset.with_format("numpy")
    actions = np.asarray(hf_dataset[ACTION], dtype=np.float32)
    states = np.asarray(hf_dataset[f"observation.{STATE}"], dtype=np.float32)[:, :action_dim]
    episodes = np.asarray(hf_dataset["episode_index"])

    # Unlike lerobot's compute_relative_action_stats, chunks are cut at the episode end instead of
    # dropped, so episodes shorter than chunk_size still count (training pads those chunks).
    running = RunningQuantileStats()
    for offset in range(min(chunk_size, len(actions))):
        starts = np.arange(len(actions) - offset)
        starts = starts[episodes[starts] == episodes[starts + offset]]
        if starts.size == 0:
            break  # no episode is longer than this offset
        running.update(actions[starts + offset] - states[starts] * mask_arr)
    relative = running.get_statistics()

    action_stats = dict(stats[ACTION])
    action_stats.update({k: np.asarray(relative[k]).tolist() for k in _STAT_KEYS if k in relative})
    action_stats[RELATIVE_MASK] = [bool(m) for m in mask]
    return {**stats, ACTION: action_stats}
