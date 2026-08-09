#!/usr/bin/env python3
"""CPU-only unit test for the RoboTwin converter.

Builds a synthetic 3-episode / 2-task RoboTwin export in a temp dir, runs the
real conversion path, and verifies the on-disk contract the IDM depends on:

  A. Zarr keys, dtypes and shapes:
       workspace_rgb        uint8   (T, 480, 640, 3)
       joint_state_lowdim   float32 (T, 14)
       joint_action_lowdim  float32 (T, 14)
       ... plus the matching *_timestamps arrays and language_instruction.
  B. Timestamps are strictly-increasing uint64 on the exact native grid
     (60 ms period, 16.666... Hz), identical across video and lowdim.
  C. joint_state_lowdim is all-zeros under the shipped `state_source: zeros`,
     and is exactly the one-step-lagged action stream under
     `state_source: previous_action` -- i.e. it is built only from actions
     strictly before t, so the training target is never copied forward.
     (NB on real RoboTwin data ~32% of consecutive action vectors are
     identical, so `previous_action` state often *coincides* with actions[t]
     even though it is never derived from it. That is why `zeros` is the
     default; see derive_joint_state().)
  D. The default `resize` mode maps 640x352 straight to 480x640 with no
     padding, and the `letterbox` alternative still pads rows [0,64)/[416,480).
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

from fractions import Fraction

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
    ROBOTWIN_FRAME_PERIOD_NS,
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
        "frame_period_ns": ROBOTWIN_FRAME_PERIOD_NS,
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
        "image": {"mode": "resize", "output_size_hw": [OUT_H, OUT_W], "pad_value": 0},
        "contact_sheet": {"enabled": False},
        "text_encoder": {"model_id": "google-t5/t5-large", "revision": "main", "commit_sha": "test"},
    }


def test_pure_functions() -> None:
    print("\n[pure functions]")

    ts = frame_timestamps_ns(5, ROBOTWIN_FRAME_PERIOD_NS)
    check(ts.dtype == np.uint64, "frame_timestamps_ns returns uint64")
    check(ROBOTWIN_FRAME_PERIOD_NS == 60_000_000, "native period is exactly 60 ms")
    check(ROBOTWIN_FPS == Fraction(50, 3), "native rate is exactly 50/3 Hz")
    check(
        np.array_equal(ts, np.array([0, 1, 2, 3, 4], dtype=np.uint64) * np.uint64(60_000_000)),
        "frame_timestamps_ns is the exact native grid (60 ms steps)",
    )
    check(
        Fraction(NS_PER_SEC) == ROBOTWIN_FPS * ROBOTWIN_FRAME_PERIOD_NS,
        "rate * period == 1e9 exactly in rational arithmetic",
    )
    check(
        not float(NS_PER_SEC / float(ROBOTWIN_FPS)).is_integer(),
        "...but 1e9 / float(50/3) is NOT integral -- which is why the period, "
        "not the fps, is the primitive",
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


def test_chunk_reader_grid_alignment() -> None:
    """Replicate chunk_reader._read_chunk's timestamp arithmetic exactly.

    This is the load-bearing check for "nothing is ever resampled". The reader
    always calls interpolate_lowdim for JOINT_POS streams and
    get_closest_indices for RGB; both are exact identities *if and only if* the
    requested timestamps land on the stored grid. That holds only when
    target_frequency is the exact double nearest 50/3, so this test pins the
    literal that ships in policy_io/robotwin.yaml.
    """
    import math

    print("\n[chunk_reader grid alignment]")
    period = ROBOTWIN_FRAME_PERIOD_NS
    target_frequency = 16.666666666666668  # must equal the policy_io literal
    check(target_frequency == 50 / 3, "policy_io target_frequency literal is exactly 50/3")

    stored = np.arange(300, dtype=np.uint64) * np.uint64(period)
    anchor = int(stored[100])

    # (horizon, shift_right_by seconds, is_action) for every stream in
    # policy_io/robotwin.yaml that has horizon > 1.
    cases = [
        (36, 0.06, True, "action.workspace_rgb"),
        (30, 0.0, True, "action.joint_action_lowdim"),
        (5, 0.0, False, "obs.workspace_rgb"),
    ]
    for horizon, shift, is_action, label in cases:
        shift_ns = shift * NS_PER_SEC
        t0 = anchor + shift_ns
        pred_duration_ns = math.ceil((horizon - 1) / target_frequency * NS_PER_SEC)
        if is_action:
            lo, hi = t0, t0 + pred_duration_ns
        else:
            lo, hi = t0 - pred_duration_ns, t0
        requested = np.linspace(lo, hi, horizon, dtype=np.float64)

        base = anchor + round(shift_ns)
        expected = base + np.arange(horizon) * period if is_action else base - (horizon - 1) * period + np.arange(horizon) * period

        check(
            pred_duration_ns == (horizon - 1) * period,
            f"{label}: span is exactly {(horizon - 1) * period} ns (got {pred_duration_ns})",
        )
        check(
            float(np.abs(requested - expected).max()) == 0.0,
            f"{label}: requested timestamps land bit-exactly on the stored grid (0 ns error)",
        )
        check(
            bool(np.isin(requested, stored.astype(np.float64)).all()),
            f"{label}: every requested timestamp is a stored sample -> interpolation is identity",
        )

    # Negative control: a rounded rate breaks the invariant.
    bad = 16.6667
    bad_span = math.ceil((36 - 1) / bad * NS_PER_SEC)
    check(bad_span != 35 * period, f"a rounded 16.6667 would drift ({bad_span} != {35 * period}) -- do not round")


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
        check(bool((diffs == ROBOTWIN_FRAME_PERIOD_NS).all()), f"{key} sits on the exact 60 ms native grid")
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

    print("\n[resize on disk]")
    frame0 = rgb[0]
    # Default `resize` fills the whole canvas: no black bands anywhere.
    check(bool((frame0[:, :, 0] > 200).all()), "resize fills all 480 rows with source content (no padding)")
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
        test_chunk_reader_grid_alignment()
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
