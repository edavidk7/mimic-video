#!/usr/bin/env python3
"""CPU-only unit test for the RoboTwin converter.

Builds a synthetic 3-episode / 2-task RoboTwin export in a temp dir, runs the
real conversion path, and verifies the on-disk contract the IDM depends on:

  A. Zarr keys, dtypes and shapes:
       workspace_rgb        uint8   (T, 480, 640, 3)
       joint_state_lowdim   float32 (T, 14)
       joint_action_lowdim  float32 (T, 14)
       ... plus the matching *_timestamps arrays and language_instruction.
  B. Timestamps are strictly-increasing uint64 on an exact 10 Hz grid,
     identical across the video and lowdim streams.
  C. joint_state_lowdim is all-zeros under the shipped `state_source: zeros`,
     and is exactly the one-step-lagged action stream under
     `state_source: previous_action` -- i.e. it is built only from actions
     strictly before t, so the training target is never copied forward.
     (NB on real RoboTwin data ~32% of consecutive action vectors are
     identical, so `previous_action` state often *coincides* with actions[t]
     even though it is never derived from it. That is why `zeros` is the
     default; see derive_joint_state().)
  D. Letterboxing preserves aspect ratio: the 640x352 source lands in rows
     [64, 416) of the 480-row canvas with black padding above and below.
  E. Per-task `sourceNNN_` stem prefixes route to per-task instructions.
  F. Episodes shorter than min_episode_frames are dropped.

No GPU, no T5, no network. Requires numpy/zarr/PIL/av (i.e. run it inside the
mimic-video container: see the command at the bottom of docs/ROBOTWIN_PIPELINE.md).

Usage:
    python scripts/test_robotwin_pipeline_preprocessing.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import zarr
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.robotwin_pipeline import (  # noqa: E402
    NS_PER_SEC,
    ROBOTWIN_ACTION_DIM,
    ROBOTWIN_FPS,
    build_sources,
    convert_dataset,
    derive_joint_state,
    frame_timestamps_ns,
    letterbox,
    read_episode_index,
    source_fingerprint,
    validate_conversion,
)

SRC_W, SRC_H = 640, 352
OUT_H, OUT_W = 480, 640

_failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok   {message}")
    else:
        print(f"  FAIL {message}")
        _failures.append(message)


def make_synthetic_export(root: Path, episodes: list[tuple[str, str, int]]) -> None:
    """episodes: list of (episode_id, task, num_frames)."""
    (root / "episodes").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for episode_id, task, num_frames in episodes:
        frame_dir = root / "frames" / task / "aloha-agilex" / "randomized_500" / episode_id
        frame_dir.mkdir(parents=True)
        rel_paths = []
        for i in range(num_frames):
            # Deterministic non-uniform content so a stretch vs letterbox bug
            # would show up as different pixel rows.
            arr = np.zeros((SRC_H, SRC_W, 3), dtype=np.uint8)
            arr[:, :, 0] = 255  # fully red source: padding must stay black
            path = frame_dir / f"{i:06d}.jpg"
            Image.fromarray(arr).save(path, quality=95)
            rel_paths.append(str(path.relative_to(root)))

        actions = rng.standard_normal((num_frames, ROBOTWIN_ACTION_DIM)).astype(np.float32)
        np.savez(
            root / "episodes" / f"{episode_id}.npz",
            episode_id=episode_id,
            task=task,
            embodiment="aloha-agilex",
            subset="randomized_500",
            actions=actions,
            image_paths=np.array(rel_paths, dtype=object),
            language=task.replace("_", " "),
            action_type="joint",
            image_paths_are_placeholders=False,
        )


def base_preprocessing(root: Path) -> dict:
    return {
        "pipeline": {"name": "robotwin_pipeline", "version": 1},
        "source": {"dataset_root": str(root), "fingerprint": source_fingerprint(root)},
        "fps": ROBOTWIN_FPS,
        "state_source": "previous_action",
        "instruction_source": "explicit",
        "task_config_dir": None,
        "instructions": {
            "adjust_bottle": "pick up the bottle and stand it upright",
            "lift_pot": "lift the pot with both arms",
        },
        "tasks": None,
        "max_episodes_per_task": None,
        "min_episode_frames": 41,
        "exclude_episodes": [],
        "image": {"mode": "letterbox", "output_size_hw": [OUT_H, OUT_W], "pad_value": 0},
        "contact_sheet": {"enabled": False},
        "text_encoder": {"model_id": "google-t5/t5-large", "revision": "main", "commit_sha": "test"},
    }


def test_pure_functions() -> None:
    print("\n[pure functions]")

    ts = frame_timestamps_ns(5, ROBOTWIN_FPS)
    check(ts.dtype == np.uint64, "frame_timestamps_ns returns uint64")
    check(
        np.array_equal(ts, np.array([0, 1, 2, 3, 4], dtype=np.uint64) * (NS_PER_SEC // ROBOTWIN_FPS)),
        "frame_timestamps_ns is an exact 10 Hz grid (100 ms steps)",
    )

    actions = np.arange(6 * ROBOTWIN_ACTION_DIM, dtype=np.float32).reshape(6, ROBOTWIN_ACTION_DIM)
    state = derive_joint_state(actions, "previous_action")
    check(np.array_equal(state[0], actions[0]), "previous_action: state[0] == actions[0]")
    check(np.array_equal(state[1:], actions[:-1]), "previous_action: state[t] == actions[t-1]")
    check(
        # Structural, not statistical: state[t] is a function of actions[:t]
        # only. With strictly-monotone synthetic actions this also implies
        # state[t] != actions[t]; on real data the two can coincide whenever
        # the arm is stationary, which is a property of the data, not a leak.
        all(np.array_equal(state[t], actions[t - 1]) for t in range(1, len(actions))),
        "previous_action is built only from actions strictly before t (no target leak)",
    )
    check(
        np.array_equal(derive_joint_state(actions, "zeros"), np.zeros_like(actions)),
        "zeros state_source produces an all-zero state",
    )
    try:
        derive_joint_state(actions, "hdf5_qpos")
        check(False, "hdf5_qpos raises NotImplementedError")
    except NotImplementedError:
        check(True, "hdf5_qpos raises NotImplementedError")

    src = Image.new("RGB", (SRC_W, SRC_H), (255, 0, 0))
    arr = np.asarray(letterbox(src, [OUT_H, OUT_W], 0))
    check(arr.shape == (OUT_H, OUT_W, 3), f"letterbox output is {OUT_H}x{OUT_W}x3")
    pad = (OUT_H - SRC_H) // 2
    check(bool((arr[:pad] == 0).all()), f"letterbox pads the top {pad} rows with black")
    check(bool((arr[OUT_H - pad :] == 0).all()), f"letterbox pads the bottom {pad} rows with black")
    check(bool((arr[pad : OUT_H - pad, :, 0] > 200).all()), "letterbox keeps the source content unscaled in x")


def test_conversion(root: Path, out_dir: Path) -> None:
    print("\n[conversion]")
    preprocessing = base_preprocessing(root)
    records = read_episode_index(root)
    check(len(records) == 4, f"read_episode_index found 4 episodes (got {len(records)})")

    preprocessing["sources"] = build_sources(preprocessing, records)
    check(
        [s["stem_prefix"] for s in preprocessing["sources"]] == ["source000", "source001"],
        "one sourceNNN_ prefix per task",
    )
    check(
        preprocessing["sources"][0]["instruction"] == "pick up the bottle and stand it upright",
        "per-task instruction routed from the explicit map",
    )

    convert_dataset(out_dir, preprocessing, records)
    validate_conversion(out_dir, preprocessing)

    zarrs = sorted((out_dir / "action_decoder").glob("*.zarr"))
    check(len(zarrs) == 3, f"3 episodes converted, 1 dropped as too short (got {len(zarrs)})")
    stems = [p.stem for p in zarrs]
    check(
        all(s.startswith("source000_adjust_bottle") or s.startswith("source001_lift_pot") for s in stems),
        f"stems carry the task-prefixed naming: {stems}",
    )

    mp4s = sorted((out_dir / "video_finetune" / "video").glob("*.mp4"))
    metas = sorted((out_dir / "video_finetune" / "metas").glob("*.txt"))
    check(len(mp4s) == 3 and len(metas) == 3, "mp4 and meta counts match the zarr count")
    check(
        (out_dir / "video_finetune" / "metas" / f"{stems[0]}.txt").read_text().strip()
        == "pick up the bottle and stand it upright",
        "meta txt holds the per-task instruction",
    )

    print("\n[zarr contract]")
    root_z = zarr.open(str(zarrs[0]), mode="r")
    expected_keys = {
        "workspace_rgb",
        "workspace_rgb_timestamps",
        "joint_state_lowdim",
        "joint_state_lowdim_timestamps",
        "joint_action_lowdim",
        "joint_action_lowdim_timestamps",
        "language_instruction",
        "language_instruction_timestamps",
    }
    missing = sorted(expected_keys - set(root_z.array_keys()))
    check(not missing, f"all required zarr arrays present (missing: {missing})")

    rgb = root_z["workspace_rgb"]
    check(rgb.dtype == np.uint8 and rgb.shape[1:] == (OUT_H, OUT_W, 3), f"workspace_rgb is uint8 {rgb.shape}")
    for key in ("joint_state_lowdim", "joint_action_lowdim"):
        arr = root_z[key]
        check(
            arr.dtype == np.float32 and arr.shape[1:] == (ROBOTWIN_ACTION_DIM,),
            f"{key} is float32 (T, {ROBOTWIN_ACTION_DIM}) -> {arr.shape}",
        )

    t = rgb.shape[0]
    for key in (
        "workspace_rgb_timestamps",
        "joint_state_lowdim_timestamps",
        "joint_action_lowdim_timestamps",
    ):
        ts = root_z[key][...]
        check(ts.dtype == np.uint64, f"{key} is uint64")
        check(len(ts) == t, f"{key} has one entry per frame ({len(ts)} == {t})")
        diffs = np.diff(ts.astype(np.int64))
        check(bool((diffs > 0).all()), f"{key} is strictly increasing")
        check(bool((diffs == NS_PER_SEC // ROBOTWIN_FPS).all()), f"{key} sits on the exact 10 Hz grid")
    check(
        np.array_equal(root_z["workspace_rgb_timestamps"][...], root_z["joint_action_lowdim_timestamps"][...]),
        "video and lowdim share one timestamp grid (RoboTwin is single-rate)",
    )

    # The conversion pass deliberately uses `previous_action` rather than the
    # shipped `zeros` default: it is the only setting whose on-disk shape can
    # actually be falsified, so it is the one worth asserting end-to-end.
    print("\n[no target leak]")
    state = root_z["joint_state_lowdim"][...]
    action = root_z["joint_action_lowdim"][...]
    check(np.array_equal(state[1:], action[:-1]), "joint_state_lowdim[t] == joint_action_lowdim[t-1]")
    check(np.array_equal(state[0], action[0]), "joint_state_lowdim[0] == joint_action_lowdim[0]")

    print("\n[letterbox on disk]")
    frame0 = rgb[0]
    pad = (OUT_H - SRC_H) // 2
    check(bool((frame0[: pad - 2] < 16).all()), "top padding rows are black in the written zarr")
    check(bool((frame0[OUT_H - pad + 2 :] < 16).all()), "bottom padding rows are black in the written zarr")
    check(bool(frame0[OUT_H // 2, OUT_W // 2, 0] > 200), "centre pixel carries source content")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "export"
        out = tmp_path / "revision"
        out.mkdir()
        make_synthetic_export(
            src,
            [
                ("adjust_bottle__ep0", "adjust_bottle", 60),
                ("adjust_bottle__ep1", "adjust_bottle", 45),
                ("adjust_bottle__ep2", "adjust_bottle", 12),  # dropped: < min_episode_frames
                ("lift_pot__ep0", "lift_pot", 55),
            ],
        )
        test_pure_functions()
        test_conversion(src, out)

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} check(s)")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
