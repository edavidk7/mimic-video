from __future__ import annotations

import collections
import math
from typing import Literal

import numpy as np
import torch


def _as_batch_list(value: object, batch_size: int) -> list:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        return [value] * batch_size
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return value
    return [value] * batch_size


def get_single_action_timestep_index_metadata(data_batch: dict) -> torch.Tensor:
    metadata_keys = [
        key
        for key in data_batch
        if key.startswith("metadata/action_full_episode_timestep_indices/")
    ]
    if len(metadata_keys) != 1:
        raise ValueError(
            "Readable SO101 validation metrics require exactly one action timestamp metadata stream; "
            f"found {metadata_keys}."
        )
    return data_batch[metadata_keys[0]]


def compute_so101_readable_action_metrics(
    pred_B_HA_A: torch.Tensor,
    gt_B_HA_A: torch.Tensor,
    data_batch: dict,
    *,
    joint_units: Literal["radians", "degrees"],
) -> dict[str, object]:
    if pred_B_HA_A.shape != gt_B_HA_A.shape:
        raise ValueError(
            "Readable SO101 validation metrics require prediction and ground-truth action shapes to match; "
            f"got pred={tuple(pred_B_HA_A.shape)} and gt={tuple(gt_B_HA_A.shape)}."
        )
    if pred_B_HA_A.ndim != 3 or pred_B_HA_A.shape[-1] != 6:
        raise ValueError(
            "Readable SO101 validation metrics require action/lowdim_concat with shape (B, H, 6); "
            f"got {tuple(pred_B_HA_A.shape)}."
        )
    if joint_units not in {"radians", "degrees"}:
        raise ValueError(
            "model.config.readable_val_joint_units must be 'radians' or 'degrees'; "
            f"got {joint_units!r}."
        )

    timestep_indices = get_single_action_timestep_index_metadata(data_batch)
    if timestep_indices.shape != pred_B_HA_A.shape[:2]:
        raise ValueError(
            "Readable SO101 validation metrics require per-action full-episode timestep metadata with shape "
            f"{tuple(pred_B_HA_A.shape[:2])}; got {tuple(timestep_indices.shape)}."
        )

    error = (pred_B_HA_A.float() - gt_B_HA_A.float()).abs()
    if joint_units == "radians":
        error = error * (180.0 / math.pi)

    scalar_sums: dict[str, float] = {"val/action_deg_mae": error.sum().item()}
    scalar_counts: dict[str, int] = {"val/action_deg_mae": error.numel()}

    per_joint_sum = error.sum(dim=(0, 1))
    per_joint_count = error.shape[0] * error.shape[1]
    for joint_idx in range(error.shape[-1]):
        key = f"val/action_deg_mae/joint_{joint_idx}"
        scalar_sums[key] = per_joint_sum[joint_idx].item()
        scalar_counts[key] = per_joint_count

    B = error.shape[0]
    episodes = _as_batch_list(data_batch["metadata/episode"], B)
    timestep_indices_np = timestep_indices.detach().cpu().numpy()
    error_np = error.detach().cpu().numpy()

    table_accumulator: dict[tuple[str, int, int], list[float | int]] = collections.defaultdict(lambda: [0.0, 0])
    for batch_idx, episode in enumerate(episodes):
        for horizon_idx in range(error_np.shape[1]):
            episode_timestep = int(timestep_indices_np[batch_idx, horizon_idx])
            for joint_idx in range(error_np.shape[2]):
                key = (str(episode), episode_timestep, joint_idx)
                table_accumulator[key][0] += float(error_np[batch_idx, horizon_idx, joint_idx])
                table_accumulator[key][1] += 1

    table_rows = [
        {
            "episode": episode,
            "episode_timestep": episode_timestep,
            "joint": joint,
            "mae_deg": total / count,
            "count": count,
        }
        for (episode, episode_timestep, joint), (total, count) in sorted(table_accumulator.items())
    ]

    return {
        "scalar_sums": scalar_sums,
        "scalar_counts": scalar_counts,
        "table_rows": table_rows,
    }
