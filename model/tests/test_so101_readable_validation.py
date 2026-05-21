from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import zarr

from cosmos_predict2.data.action.chunk_reader import ChunkReader
from cosmos_predict2.data.action.types import LieRepr, NormalizationType, ObsType, S_TO_NS
from cosmos_predict2.models.world2action_readable_metrics import compute_so101_readable_action_metrics
from imaginaire.utils import callback as callback_mod


def test_chunk_reader_action_metadata_maps_to_full_episode_timestep_indices(tmp_path):
    episode_path = tmp_path / "episode_000003.zarr"
    root = zarr.open(str(episode_path), mode="w")
    timestamps = np.arange(5, dtype=np.int64) * (S_TO_NS // 10)
    root.create_dataset("joint_action_lowdim", data=np.zeros((5, 6), dtype=np.float32))
    root.create_dataset("joint_action_lowdim_timestamps", data=timestamps)
    root.create_dataset("joint_state_lowdim", data=np.zeros((5, 6), dtype=np.float32))
    root.create_dataset("joint_state_lowdim_timestamps", data=timestamps)

    reader = ChunkReader(
        [episode_path],
        data_components={
            "action/joint_action_lowdim": {
                "obs_type": ObsType.JOINT_POS,
                "repr": LieRepr.ABSOLUTE,
                "normalization_type": NormalizationType.VARIANCE,
                "horizon": 3,
                "target_frequency": 10,
                "shift_right_by": 0,
            },
            "obs/joint_state_lowdim": {
                "obs_type": ObsType.JOINT_POS,
                "repr": LieRepr.ABSOLUTE,
                "normalization_type": NormalizationType.VARIANCE,
                "horizon": 1,
                "target_frequency": 10,
                "shift_right_by": 0,
            },
        },
        timestep_anchor="joint_state_lowdim",
        should_include_padded_tails=True,
    )

    chunk = reader.read_chunk(1)

    np.testing.assert_array_equal(
        chunk["metadata/action_timestamps/joint_action_lowdim"],
        np.array([1, 2, 3], dtype=np.int64) * (S_TO_NS // 10),
    )
    np.testing.assert_array_equal(
        chunk["metadata/action_full_episode_timestep_indices/joint_action_lowdim"],
        np.array([1, 2, 3], dtype=np.int64),
    )
    assert chunk["metadata/episode"] == "episode_000003"
    assert chunk["metadata/episode_id"] == np.array(3, dtype=np.int64)
    assert chunk["metadata/anchor_timestamp"] == np.array(S_TO_NS // 10, dtype=np.int64)


def test_so101_readable_metric_converts_radians_to_degrees_and_groups_by_timestep():
    pred = torch.zeros((1, 2, 6), dtype=torch.float32)
    gt = torch.full((1, 2, 6), math.pi / 180.0, dtype=torch.float32)
    metrics = compute_so101_readable_action_metrics(
        pred,
        gt,
        {
            "metadata/episode": ["episode_000001"],
            "metadata/action_full_episode_timestep_indices/joint_action_lowdim": torch.tensor([[7, 8]]),
        },
        joint_units="radians",
    )

    assert metrics["scalar_sums"]["val/action_deg_mae"] == pytest.approx(12.0)
    assert metrics["scalar_counts"]["val/action_deg_mae"] == 12
    assert metrics["scalar_sums"]["val/action_deg_mae/joint_0"] == pytest.approx(2.0)
    assert metrics["scalar_counts"]["val/action_deg_mae/joint_0"] == 2
    assert metrics["table_rows"][0] == {
        "episode": "episode_000001",
        "episode_timestep": 7,
        "joint": 0,
        "mae_deg": pytest.approx(1.0),
        "count": 1,
    }


def test_so101_readable_metric_rejects_non_6d_actions():
    pred = torch.zeros((1, 2, 7), dtype=torch.float32)
    gt = torch.zeros((1, 2, 7), dtype=torch.float32)
    with pytest.raises(ValueError, match=r"shape \(B, H, 6\)"):
        compute_so101_readable_action_metrics(
            pred,
            gt,
            {
                "metadata/episode": ["episode_000001"],
                "metadata/action_full_episode_timestep_indices/joint_action_lowdim": torch.tensor([[7, 8]]),
            },
            joint_units="radians",
        )


def test_wandb_callback_aggregates_readable_validation_payload(monkeypatch):
    logged = []

    class FakeTable:
        def __init__(self, columns, data):
            self.columns = columns
            self.data = data

    monkeypatch.setattr(callback_mod.wandb, "run", SimpleNamespace())
    monkeypatch.setattr(callback_mod.wandb, "Table", FakeTable)
    monkeypatch.setattr(callback_mod.wandb, "log", lambda payload, step: logged.append((payload, step)))

    cb = callback_mod.WandBCallback(enabled=True)
    cb.on_validation_start.__wrapped__(cb, model=None, dataloader_val=None, iteration=10)
    cb.on_validation_step_end.__wrapped__(
        cb,
        model=None,
        data_batch={},
        output_batch={
            "readable_val_metrics": {
                "scalar_sums": {"val/action_deg_mae": 6.0},
                "scalar_counts": {"val/action_deg_mae": 3},
                "table_rows": [
                    {
                        "episode": "episode_000001",
                        "episode_timestep": 4,
                        "joint": 2,
                        "mae_deg": 2.0,
                        "count": 3,
                    }
                ],
            }
        },
        loss=torch.tensor(4.0),
        iteration=10,
    )
    cb.on_validation_end.__wrapped__(cb, model=None, iteration=10)

    assert len(logged) == 1
    payload, step = logged[0]
    assert step == 10
    assert payload["val/loss"] == 4.0
    assert payload["val/action_deg_mae"] == 2.0
    assert payload["val/action_deg_mae_by_timestep"].columns == [
        "episode",
        "episode_timestep",
        "joint",
        "mae_deg",
        "count",
    ]
    assert payload["val/action_deg_mae_by_timestep"].data == [["episode_000001", 4, 2, 2.0, 3]]
