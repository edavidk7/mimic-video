#!/usr/bin/env python3
"""RoboTwin 2.0 preprocessing + training launcher.

This is the RoboTwin analogue of ``scripts/so101_pipeline.py``. It reads the
already-extracted ``video2vla`` RoboTwin export

    <dataset_root>/episodes/<episode_id>.npz
    <dataset_root>/frames/<task>/<embodiment>/<subset>/<episode_id>/NNNNNN.jpg

and produces the exact same on-disk cache layout the Cosmos video finetune and
the World2Action IDM already consume:

    data/robotwin/<dataset_name>/<revision>/
      preprocessing.yaml
      video_finetune/video/<stem>.mp4
      video_finetune/metas/<stem>.txt
      video_finetune/t5_xxl/<stem>.pickle
      action_decoder/<stem>.zarr

The training-launch half (Hydra override construction, dry runs, torchrun) is
imported verbatim from ``so101_pipeline`` so the two launchers cannot drift.

Key RoboTwin-specific decisions (see docs/ROBOTWIN_PIPELINE.md for the full
rationale):

* **Resolution.** RoboTwin frames are 640x352 (WxH); the Cosmos path takes
  480x640 (HxW). The default is a plain resize, done once here in
  preprocessing. Since the zarr then holds exactly 480x640,
  ``CosmosProcessImage``'s 2-tuple ``Resize`` is a no-op -- the image is
  resized once, not twice. ``letterbox`` and ``crop`` remain available for
  ablations.
* **Proprioception.** The npz export does NOT carry robot state. The raw
  RoboTwin HDF5 (which has ``qpos``) is not present on this filesystem, so
  ``preprocessing.state_source`` is a *required*, explicit config key. It
  never silently defaults, and ``hdf5_qpos`` fails loudly with instructions.
* **Rate: 16.666... Hz, and nothing is ever resampled.** The native period is
  exactly 60 ms. Frames are passed through one-for-one -- no interpolation, no
  dropping, no duplication, at any stage. The frame *period* (an exact
  integer, 60_000_000 ns) is the primitive rather than a floating-point fps,
  because 1e9 / float(50/3) == 59999999.99999999 is NOT integral and would
  reintroduce drift.

  Note ``benchmarks/robotwin/configs/robotwin.yaml`` claims ``action_hz: 10.0``
  / ``image_fps: 10.0``. That is stale and wrong; the true rate is 16.666... Hz.

  Video and lowdim share one timestamp grid (one action per frame).
* **Language.** One T5 embedding per *task* (15 tasks), routed through the
  existing multi-source ``sourceNNN_`` stem-prefix mechanism.

Usage:
    python scripts/robotwin_pipeline.py --config configs/robotwin/idm_train.yaml
"""

import argparse
import hashlib
import json
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import yaml
import zarr
from numcodecs import Blosc
from PIL import Image, ImageDraw
from tqdm import tqdm

# Make the repo importable when called directly.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.so101_pipeline import (  # noqa: E402
    dump_yaml,
    load_t5_components,
    load_yaml,
    require_mapping,
    resolve_model_commit_sha,
    run_training,
    write_video,
    write_zarr_episode,
)

NS_PER_SEC = 1_000_000_000

# RoboTwin 2.0 runs at 16.666... Hz: a frame period of exactly 60 ms, for both
# the camera and the joint command stream (one action per frame).
#
# The PERIOD is the primitive, not an fps float. 1e9 / float(50/3) evaluates to
# 59999999.99999999, so any fps-based grid arithmetic accumulates error; the
# integer period is exact and every timestamp is an exact uint64 multiple of it.
#
# NOTE: benchmarks/robotwin/configs/robotwin.yaml declares action_hz: 10.0 /
# image_fps: 10.0. That file is stale and must not be trusted for the data rate.
ROBOTWIN_FRAME_PERIOD_NS = 60_000_000
ROBOTWIN_FPS = Fraction(NS_PER_SEC, ROBOTWIN_FRAME_PERIOD_NS)  # exactly 50/3

# The fps value declared to the Cosmos video dataset/DiT. This is deliberately
# NOT the native 16.666... Hz -- see the comment on train_datasets["robotwin"]
# in configs/defaults/data_video.py. Frame selection in dataset_video.Dataset
# depends only on the RATIO data_fps / effective_fps, so setting both to 10.0
# yields step == 1.0 (every native frame, no resampling) while keeping the
# scalar fps conditioning token at the 10 the backbone was pretrained with.
COSMOS_FPS_TOKEN = 10

# Bimanual ALOHA-AgileX: 2 arms x (6 joints + 1 gripper).
ROBOTWIN_ACTION_DIM = 14
ROBOTWIN_GRIPPER_INDICES = (6, 13)

# Bump whenever the on-disk cache format changes so stale revisions are
# rebuilt instead of silently reused.
#   v2: true 16.666 Hz timing (was an incorrect 10 Hz grid); resize by default.
PIPELINE_VERSION = 2

CACHE_DIR_NAME = "robotwin"

STATE_SOURCES = ("previous_action", "zeros", "hdf5_qpos")
INSTRUCTION_SOURCES = ("task_config", "npz_language", "explicit")
IMAGE_MODES = ("resize", "letterbox", "crop")


# --------------------------------------------------------------------------
# config normalization
# --------------------------------------------------------------------------


def _require_str(data: dict[str, Any], key: str, *, context: str, choices: tuple[str, ...] | None = None) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        allowed = f" One of: {list(choices)}." if choices else ""
        raise ValueError(f"{context}.{key} is required and must be a non-empty string.{allowed}")
    value = value.strip()
    if choices is not None and value not in choices:
        raise ValueError(f"{context}.{key}={value!r} is not supported. One of: {list(choices)}.")
    return value


def normalize_image_config(image: dict[str, Any]) -> dict[str, Any]:
    mode = image.get("mode", "resize")
    if mode not in IMAGE_MODES:
        raise ValueError(f"preprocessing.image.mode={mode!r} is not supported. One of: {list(IMAGE_MODES)}.")

    output_size_hw = image.get("output_size_hw", [480, 640])
    if (
        not isinstance(output_size_hw, list)
        or len(output_size_hw) != 2
        or not all(isinstance(x, int) and x > 0 for x in output_size_hw)
    ):
        raise ValueError("preprocessing.image.output_size_hw must be two positive integers: [height, width].")

    # Unlike so101_pipeline this is a *warning-level* constraint rather than a
    # hard raise, but the Cosmos VAE/DiT path and every registered
    # `train_datasets` entry assume 480x640, so anything else is opt-in and
    # requires the matching dataloading/policy_io edits.
    if output_size_hw != [480, 640]:
        raise ValueError(
            "The current Cosmos training path requires preprocessing.image.output_size_hw: [480, 640]. "
            "Change train_datasets[...].video_size, policy_io.img_resize_sizes and the VAE assumptions "
            "before relaxing this."
        )

    pad_value = image.get("pad_value", 0)
    if not isinstance(pad_value, int) or not 0 <= pad_value <= 255:
        raise ValueError("preprocessing.image.pad_value must be an integer in [0, 255].")

    return {"mode": mode, "output_size_hw": output_size_hw, "pad_value": pad_value}


def normalize_preprocessing(config: dict[str, Any], *, text_encoder_commit_sha: str) -> dict[str, Any]:
    """Validate the user YAML and produce the canonical cache key.

    The returned mapping is written verbatim to ``preprocessing.yaml`` inside
    the revision dir and compared field-by-field on the next run: any change
    to any knob here forces a rebuild into a fresh revision.
    """
    preprocessing = require_mapping(config, "preprocessing")

    dataset_root = Path(_require_str(preprocessing, "dataset_root", context="preprocessing")).expanduser()
    if not (dataset_root / "episodes").is_dir():
        raise FileNotFoundError(f"preprocessing.dataset_root has no episodes/ directory: {dataset_root}")
    if not (dataset_root / "frames").is_dir():
        raise FileNotFoundError(f"preprocessing.dataset_root has no frames/ directory: {dataset_root}")

    # `state_source` is deliberately required with no default. The RoboTwin npz
    # export does not carry proprioception and silently substituting the action
    # would leak the training target, so the operator has to state their choice.
    state_source = _require_str(preprocessing, "state_source", context="preprocessing", choices=STATE_SOURCES)
    instruction_source = _require_str(
        preprocessing, "instruction_source", context="preprocessing", choices=INSTRUCTION_SOURCES
    )

    task_config_dir = preprocessing.get("task_config_dir")
    if instruction_source == "task_config":
        if not isinstance(task_config_dir, str) or not task_config_dir.strip():
            raise ValueError("preprocessing.task_config_dir is required when instruction_source: task_config.")
        task_config_dir = str(Path(task_config_dir).expanduser())
        if not Path(task_config_dir).is_dir():
            raise FileNotFoundError(f"preprocessing.task_config_dir does not exist: {task_config_dir}")
    else:
        task_config_dir = None

    explicit_instructions = preprocessing.get("instructions") or {}
    if not isinstance(explicit_instructions, dict):
        raise ValueError("preprocessing.instructions must be a mapping of task -> instruction.")
    if instruction_source == "explicit" and not explicit_instructions:
        raise ValueError("preprocessing.instructions must be non-empty when instruction_source: explicit.")

    tasks = preprocessing.get("tasks")
    if tasks is not None:
        if not isinstance(tasks, list) or not tasks or not all(isinstance(t, str) and t for t in tasks):
            raise ValueError("preprocessing.tasks must be null (all tasks) or a non-empty list of task names.")
        tasks = sorted(set(tasks))

    max_episodes_per_task = preprocessing.get("max_episodes_per_task")
    if max_episodes_per_task is not None and (
        not isinstance(max_episodes_per_task, int) or max_episodes_per_task <= 0
    ):
        raise ValueError("preprocessing.max_episodes_per_task must be null or a positive integer.")

    # 5 obs frames + 36 future video frames is the smallest window the default
    # policy_io asks for; shorter episodes would be almost entirely tail-padded.
    min_episode_frames = preprocessing.get("min_episode_frames", 41)
    if not isinstance(min_episode_frames, int) or min_episode_frames < 3:
        raise ValueError("preprocessing.min_episode_frames must be an integer >= 3.")

    exclude_episodes = preprocessing.get("exclude_episodes") or []
    if not isinstance(exclude_episodes, list) or not all(isinstance(x, str) for x in exclude_episodes):
        raise ValueError("preprocessing.exclude_episodes must be a list of episode_id strings.")

    if "fps" in preprocessing:
        raise ValueError(
            "preprocessing.fps was removed: RoboTwin runs at 16.666... Hz, which has no exact integer fps. "
            "Use preprocessing.frame_period_ns instead (60_000_000 for native RoboTwin)."
        )
    frame_period_ns = preprocessing.get("frame_period_ns", ROBOTWIN_FRAME_PERIOD_NS)
    if not isinstance(frame_period_ns, int) or frame_period_ns <= 0:
        raise ValueError("preprocessing.frame_period_ns must be a positive integer number of nanoseconds.")
    if frame_period_ns != ROBOTWIN_FRAME_PERIOD_NS:
        raise ValueError(
            f"preprocessing.frame_period_ns={frame_period_ns} but RoboTwin 2.0 is recorded with a "
            f"{ROBOTWIN_FRAME_PERIOD_NS} ns period ({ROBOTWIN_FPS} Hz). This pipeline never resamples, so the "
            "period must match the source exactly."
        )

    contact_sheet = preprocessing.get("contact_sheet") or {}
    if not isinstance(contact_sheet, dict):
        raise ValueError("preprocessing.contact_sheet must be a mapping.")

    text_encoder = preprocessing.get("text_encoder") or {}
    if not isinstance(text_encoder, dict):
        raise ValueError("preprocessing.text_encoder must be a mapping.")

    fingerprint = source_fingerprint(dataset_root)

    return {
        "pipeline": {"name": "robotwin_pipeline", "version": PIPELINE_VERSION},
        "source": {
            "dataset_root": str(dataset_root),
            "fingerprint": fingerprint,
        },
        "frame_period_ns": frame_period_ns,
        "state_source": state_source,
        "instruction_source": instruction_source,
        "task_config_dir": task_config_dir,
        "instructions": {str(k): str(v) for k, v in sorted(explicit_instructions.items())},
        "tasks": tasks,
        "max_episodes_per_task": max_episodes_per_task,
        "min_episode_frames": min_episode_frames,
        "exclude_episodes": sorted(set(exclude_episodes)),
        "image": normalize_image_config(require_mapping(preprocessing, "image")),
        "contact_sheet": {"enabled": bool(contact_sheet.get("enabled", False))},
        "text_encoder": {
            "model_id": str(text_encoder.get("model_id", "google-t5/t5-large")),
            "revision": str(text_encoder.get("revision", "main")),
            "commit_sha": text_encoder_commit_sha,
        },
    }


def source_fingerprint(dataset_root: Path) -> str:
    """Content key for the npz export: sha256 over sorted (name, size) pairs.

    RoboTwin has no HF commit SHA, so this stands in for one. Size-only is
    enough to catch a re-export or a partial download; it deliberately ignores
    mtime so that an rsync that only touches timestamps does not invalidate a
    multi-hour conversion.
    """
    digest = hashlib.sha256()
    paths = sorted((dataset_root / "episodes").glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz episodes under {dataset_root / 'episodes'}.")
    for path in paths:
        digest.update(f"{path.name}:{path.stat().st_size}\n".encode())
    return f"{digest.hexdigest()}:{len(paths)}"


def get_force(config: dict[str, Any]) -> bool:
    return bool(require_mapping(config, "preprocessing").get("force", False))


# --------------------------------------------------------------------------
# revision cache
# --------------------------------------------------------------------------


def revision_base(preprocessing: dict[str, Any]) -> Path:
    dataset_name = Path(preprocessing["source"]["dataset_root"]).name
    return _REPO_ROOT / "data" / CACHE_DIR_NAME / dataset_name


def load_cached_preprocessing(path: Path) -> dict[str, Any] | None:
    cache_path = path / "preprocessing.yaml"
    if not cache_path.exists():
        return None
    return load_yaml(cache_path)


def select_revision(preprocessing: dict[str, Any], *, force: bool) -> tuple[int, Path, bool]:
    base = revision_base(preprocessing)
    base.mkdir(parents=True, exist_ok=True)

    existing = sorted(int(p.name) for p in base.iterdir() if p.is_dir() and p.name.isdigit())
    for revision in existing:
        path = base / str(revision)
        if load_cached_preprocessing(path) == preprocessing:
            return revision, path, force

    next_revision = existing[-1] + 1 if existing else 1
    return next_revision, base / str(next_revision), True


# --------------------------------------------------------------------------
# episode discovery
# --------------------------------------------------------------------------


def read_episode_index(dataset_root: Path) -> list[dict[str, Any]]:
    """Scan episodes/*.npz and return lightweight per-episode metadata.

    Only the scalar header fields are read eagerly; ``actions`` and
    ``image_paths`` are re-read during conversion so this stays cheap on the
    full 7.4k-episode export.
    """
    records: list[dict[str, Any]] = []
    paths = sorted((dataset_root / "episodes").glob("*.npz"))
    for path in tqdm(paths, desc="Indexing RoboTwin episodes", unit="episode"):
        with np.load(path, allow_pickle=True) as data:
            required = {"episode_id", "task", "actions", "image_paths", "language", "action_type"}
            missing = sorted(required - set(data.files))
            if missing:
                raise ValueError(f"{path} is missing required npz keys: {missing}")
            action_type = str(data["action_type"])
            if action_type != "joint":
                raise ValueError(
                    f"{path} has action_type={action_type!r}; this pipeline only handles joint-space RoboTwin "
                    "exports (the policy_io/transform chain has no Lie/EEF handling)."
                )
            if bool(data["image_paths_are_placeholders"]) if "image_paths_are_placeholders" in data.files else False:
                raise ValueError(f"{path} has image_paths_are_placeholders=True; frames are not on disk.")
            records.append(
                {
                    "npz_path": path,
                    "episode_id": str(data["episode_id"]),
                    "task": str(data["task"]),
                    "language": str(data["language"]),
                    "num_frames": int(data["actions"].shape[0]),
                    "action_dim": int(data["actions"].shape[1]),
                }
            )
    return records


def build_sources(preprocessing: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One source (== one T5 embedding, one ``sourceNNN_`` stem prefix) per task."""
    tasks = sorted({r["task"] for r in records})
    requested = preprocessing["tasks"]
    if requested is not None:
        unknown = sorted(set(requested) - set(tasks))
        if unknown:
            raise ValueError(f"preprocessing.tasks lists tasks that are not in the export: {unknown}")
        tasks = sorted(requested)

    instructions = resolve_instructions(preprocessing, records, tasks)
    return [
        {
            "task": task,
            "instruction": instructions[task],
            "stem_prefix": f"source{idx:03d}",
        }
        for idx, task in enumerate(tasks)
    ]


def resolve_instructions(
    preprocessing: dict[str, Any], records: list[dict[str, Any]], tasks: list[str]
) -> dict[str, str]:
    """Map each task to the single natural-language string T5 will encode."""
    source = preprocessing["instruction_source"]
    npz_language = {r["task"]: r["language"] for r in records}

    if source == "npz_language":
        # The npz `language` field is just the task name with underscores
        # replaced by spaces ("adjust bottle"). Usable, but far weaker
        # conditioning than the curated per-task instruction.
        return {task: npz_language[task] for task in tasks}

    if source == "explicit":
        explicit = preprocessing["instructions"]
        missing = sorted(set(tasks) - set(explicit))
        if missing:
            raise ValueError(f"preprocessing.instructions is missing entries for tasks: {missing}")
        return {task: explicit[task] for task in tasks}

    # task_config: read `dataset.default_instruction` out of the RoboTwin
    # benchmark task yamls, with an explicit override map on top and the npz
    # `language` string as a last-resort fallback (a couple of task yamls do
    # not define default_instruction).
    config_dir = Path(preprocessing["task_config_dir"])
    overrides = preprocessing["instructions"]
    resolved: dict[str, str] = {}
    for task in tasks:
        if task in overrides:
            resolved[task] = overrides[task]
            continue
        instruction = read_task_default_instruction(config_dir, task)
        if instruction is None:
            print(
                f"WARNING: no default_instruction for task {task!r} under {config_dir}; "
                f"falling back to the npz language string {npz_language[task]!r}. "
                "Add it to preprocessing.instructions to override.",
                flush=True,
            )
            instruction = npz_language[task]
        resolved[task] = instruction
    return resolved


def read_task_default_instruction(config_dir: Path, task: str) -> str | None:
    """Find ``dataset.default_instruction`` in <config_dir>/<task>*.yaml."""
    candidates = sorted(config_dir.glob(f"{task}*.yaml"))
    for candidate in candidates:
        with candidate.open() as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            continue
        dataset = data.get("dataset")
        if not isinstance(dataset, dict):
            continue
        value = dataset.get("default_instruction")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


# --------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------


def letterbox(img: Image.Image, output_size_hw: list[int], pad_value: int) -> Image.Image:
    """Aspect-preserving resize into ``output_size_hw`` with symmetric padding.

    Alternative to the default `resize` mode, kept for ablations. For RoboTwin
    this scales 640x352 by 1.0 and pads 64 black rows top and bottom.
    """
    out_h, out_w = output_size_hw
    src_w, src_h = img.size
    scale = min(out_w / src_w, out_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (out_w, out_h), (pad_value, pad_value, pad_value))
    canvas.paste(resized, ((out_w - new_w) // 2, (out_h - new_h) // 2))
    return canvas


def center_crop_to_aspect(img: Image.Image, output_size_hw: list[int]) -> Image.Image:
    """Centre-crop to the target aspect, then resize. Alternative to `resize`;
    for RoboTwin this discards ~26% of the horizontal field of view."""
    out_h, out_w = output_size_hw
    src_w, src_h = img.size
    target_aspect = out_w / out_h
    src_aspect = src_w / src_h
    if src_aspect > target_aspect:
        crop_w = int(round(src_h * target_aspect))
        left = (src_w - crop_w) // 2
        img = img.crop((left, 0, left + crop_w, src_h))
    else:
        crop_h = int(round(src_w / target_aspect))
        top = (src_h - crop_h) // 2
        img = img.crop((0, top, src_w, top + crop_h))
    return img.resize((out_w, out_h), Image.Resampling.BILINEAR)


def process_frame(path: Path, image_cfg: dict[str, Any]) -> np.ndarray:
    """Bring one source JPEG to exactly ``output_size_hw``.

    The default `resize` maps 640x352 straight to 480x640. This happens once,
    here; because the zarr then already holds 480x640, the downstream
    CosmosProcessImage `Resize((480, 640))` is a no-op rather than a second
    resampling of the image.
    """
    out_h, out_w = image_cfg["output_size_hw"]
    with Image.open(path) as raw:
        img = raw.convert("RGB")
        mode = image_cfg["mode"]
        if mode == "resize":
            img = img.resize((out_w, out_h), Image.Resampling.BILINEAR)
        elif mode == "letterbox":
            img = letterbox(img, image_cfg["output_size_hw"], image_cfg["pad_value"])
        elif mode == "crop":
            img = center_crop_to_aspect(img, image_cfg["output_size_hw"])
        else:  # pragma: no cover - guarded by normalize_image_config
            raise ValueError(f"Unknown image mode {mode!r}.")
        return np.asarray(img, dtype=np.uint8)


def read_episode_frames(dataset_root: Path, image_paths: np.ndarray, image_cfg: dict[str, Any]) -> np.ndarray:
    out_h, out_w = image_cfg["output_size_hw"]
    frames = np.empty((len(image_paths), out_h, out_w, 3), dtype=np.uint8)
    for i, rel in enumerate(image_paths):
        path = dataset_root / str(rel)
        if not path.exists():
            raise FileNotFoundError(f"Missing RoboTwin frame {path} (row {i}).")
        frames[i] = process_frame(path, image_cfg)
    return frames


# --------------------------------------------------------------------------
# state / timestamps
# --------------------------------------------------------------------------


def derive_joint_state(actions: np.ndarray, state_source: str) -> np.ndarray:
    """Produce ``joint_state_lowdim`` for an episode.

    ``zeros`` (recommended default for RoboTwin)
        No proprioceptive signal at all; tensor shapes are unchanged so the
        14-dim contract and the VARIANCE normalizer still work (the normalizer
        maps std < 1e-5 to scale 1.0, so a constant stream is safe). This is
        the shipped default because of the measurement below.

    ``previous_action``
        ``state[t] = actions[t-1]``, ``state[0] = actions[0]``. On ALOHA-style
        joint-position control the commanded pose at t-1 is roughly what the
        arm has reached by t, so in principle this is the closest honest
        stand-in for the missing ``qpos``, and it never exposes ``actions[t]``
        or anything later.

        HOWEVER, measured on this export (37 episodes sampled across all 15
        tasks): **31.6% of consecutive action vectors are bit-identical** and
        the mean per-step change is only 0.0077 rad. So ``actions[t-1]`` is
        equal to (or within ~0.008 of) ``actions[t]`` most of the time, which
        makes the first few steps of the predicted chunk almost free. That is
        exactly the proprio-shortcut failure mode the so101 configs warn
        about. Treat this as opt-in: only use it with a high
        ``model.obs_dropout`` (>= 0.35) and confirm that *raising* obs_dropout
        further actually degrades validation loss. If it does not, the decoder
        is ignoring the video cross-attention and the run is meaningless.

    ``hdf5_qpos``
        The correct long-term answer. Not implementable from the current
        export; raises with instructions.
    """
    if state_source == "previous_action":
        state = np.empty_like(actions)
        state[0] = actions[0]
        state[1:] = actions[:-1]
        return state
    if state_source == "zeros":
        return np.zeros_like(actions)
    if state_source == "hdf5_qpos":
        raise NotImplementedError(
            "state_source: hdf5_qpos requires the raw RoboTwin HDF5 (which contains the `qpos` dataset). "
            "The video2vla npz export under preprocessing.dataset_root does not carry it, and no *.hdf5 "
            "files were found on this filesystem. Re-run scripts/robotwin_raw_to_video2vla_npz.py with a "
            "state-export path added, then extend derive_joint_state() to read it."
        )
    raise ValueError(f"Unknown state_source {state_source!r}.")  # pragma: no cover


def frame_timestamps_ns(num_frames: int, frame_period_ns: int) -> np.ndarray:
    """Synthesize the uint64 nanosecond grid: ``timestamp[i] = i * period``.

    RoboTwin gives no wall-clock timestamps and every frame is one native
    sample, so the grid is exact integer arithmetic with zero drift by
    construction. There is no resampling here: one source frame in, one
    timestamp out.

    The period is required to be a positive integer number of nanoseconds.
    That is the exact form of the "the rate must divide 1e9 evenly" guarantee:
    at 16.666... Hz the period is exactly 60_000_000 ns, whereas the float
    expression ``1e9 / (50/3)`` evaluates to 59999999.99999999 and would
    silently reintroduce sub-nanosecond drift.
    """
    if not isinstance(frame_period_ns, int) or frame_period_ns <= 0:
        raise ValueError(f"frame_period_ns must be a positive integer, got {frame_period_ns!r}.")
    return (np.arange(num_frames, dtype=np.uint64) * np.uint64(frame_period_ns)).astype(np.uint64)


# --------------------------------------------------------------------------
# conversion
# --------------------------------------------------------------------------


def write_video_at_period(path: Path, frames: np.ndarray, frame_period_ns: int) -> None:
    """Encode the mp4 at the true native rate (a Fraction, 50/3 for RoboTwin).

    Every frame is written exactly once -- this is a container-rate annotation,
    not a resample. The rate is only metadata for human inspection: training
    reads `data_fps` from the dataset config and never consults the container
    (dataset_video.Dataset: `fps = self.data_fps or vr.get_avg_fps()`).

    Some PyAV builds reject a Fraction rate, so fall back to the nearest int
    rather than failing a multi-hour conversion on a metadata field.
    """
    rate = Fraction(NS_PER_SEC, frame_period_ns)
    try:
        write_video(path, frames, fps=rate)
    except (TypeError, ValueError, RuntimeError) as exc:
        fallback = round(float(rate))
        print(
            f"WARNING: PyAV rejected the exact container rate {rate} for {path.name} ({exc}); "
            f"writing the mp4 header as {fallback} fps. Frame content and count are unchanged, "
            "and training does not read the container rate.",
            flush=True,
        )
        write_video(path, frames, fps=fallback)


def make_contact_sheet(path: Path, dataset_root: Path, records: list[dict[str, Any]], image_cfg: dict[str, Any]) -> None:
    thumbs: list[Image.Image] = []
    for record in tqdm(records, desc="Building contact sheet", unit="episode"):
        with np.load(record["npz_path"], allow_pickle=True) as data:
            image_paths = data["image_paths"]
        length = len(image_paths)
        for frac in (0.0, 0.5, 0.95):
            idx = int(round((length - 1) * frac))
            arr = process_frame(dataset_root / str(image_paths[idx]), image_cfg)
            img = Image.fromarray(arr).resize((320, 240))
            draw = ImageDraw.Draw(img)
            draw.rectangle((0, 0, 200, 22), fill=(255, 255, 255))
            draw.text((4, 4), f"{record['task']} {frac:.2f}", fill=(0, 0, 0))
            thumbs.append(img)

    if not thumbs:
        return
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 320, rows * 240), (255, 255, 255))
    for idx, img in enumerate(thumbs):
        sheet.paste(img, ((idx % cols) * 320, (idx // cols) * 240))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def select_episodes(preprocessing: dict[str, Any], records: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    excluded = set(preprocessing["exclude_episodes"])
    min_frames = preprocessing["min_episode_frames"]
    selected = []
    dropped_short = 0
    for record in sorted((r for r in records if r["task"] == task), key=lambda r: r["episode_id"]):
        if record["episode_id"] in excluded:
            continue
        if record["num_frames"] < min_frames:
            dropped_short += 1
            continue
        selected.append(record)
    limit = preprocessing["max_episodes_per_task"]
    if limit is not None:
        selected = selected[:limit]
    if dropped_short:
        print(f"  {task}: dropped {dropped_short} episodes shorter than {min_frames} frames.", flush=True)
    if not selected:
        raise ValueError(f"No episodes left for task {task!r} after filtering.")
    return selected


def convert_dataset(revision_dir: Path, preprocessing: dict[str, Any], records: list[dict[str, Any]]) -> None:
    dataset_root = Path(preprocessing["source"]["dataset_root"])
    image_cfg = preprocessing["image"]
    frame_period_ns = preprocessing["frame_period_ns"]
    state_source = preprocessing["state_source"]
    sources = preprocessing["sources"]

    video_dir = revision_dir / "video_finetune"
    action_dir = revision_dir / "action_decoder"
    (video_dir / "video").mkdir(parents=True, exist_ok=True)
    (video_dir / "metas").mkdir(parents=True, exist_ok=True)
    action_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []

    for source in sources:
        task = source["task"]
        selected = select_episodes(preprocessing, records, task)
        print(
            f"Converting {len(selected)} episodes for task {task!r} "
            f"(prefix {source['stem_prefix']}, instruction {source['instruction']!r}).",
            flush=True,
        )

        if preprocessing["contact_sheet"]["enabled"]:
            make_contact_sheet(
                revision_dir / f"contact_sheet_{source['stem_prefix']}.jpg",
                dataset_root,
                selected[:3],
                image_cfg,
            )

        for local_idx, record in enumerate(
            tqdm(selected, desc=f"Converting {task}", unit="episode")
        ):
            with np.load(record["npz_path"], allow_pickle=True) as data:
                actions = np.asarray(data["actions"], dtype=np.float32)
                image_paths = data["image_paths"]

            if actions.ndim != 2 or actions.shape[1] != ROBOTWIN_ACTION_DIM:
                raise ValueError(
                    f"{record['npz_path']}: expected actions of shape (T, {ROBOTWIN_ACTION_DIM}), "
                    f"got {actions.shape}."
                )
            if len(image_paths) != actions.shape[0]:
                raise ValueError(
                    f"{record['npz_path']}: {len(image_paths)} frames vs {actions.shape[0]} actions. "
                    "RoboTwin must have exactly one action per frame."
                )
            if not np.isfinite(actions).all():
                raise ValueError(f"{record['npz_path']}: actions contain NaN/Inf.")

            frames = read_episode_frames(dataset_root, image_paths, image_cfg)
            joint_state = derive_joint_state(actions, state_source)
            timestamps_ns = frame_timestamps_ns(actions.shape[0], frame_period_ns)

            stem = f"{source['stem_prefix']}_{task}_episode_{local_idx:06d}"
            write_video_at_period(video_dir / "video" / f"{stem}.mp4", frames, frame_period_ns)
            (video_dir / "metas" / f"{stem}.txt").write_text(source["instruction"] + "\n")
            write_zarr_episode(
                action_dir / f"{stem}.zarr",
                frames=frames,
                # RoboTwin runs the camera and the joint command stream on the
                # same 10 Hz clock, so both streams share one timestamp grid.
                video_timestamps_ns=timestamps_ns,
                lowdim_timestamps_ns=timestamps_ns,
                joint_state=joint_state,
                joint_action=actions,
                instruction=source["instruction"],
            )
            manifest.append(
                {
                    "stem": stem,
                    "task": task,
                    "episode_id": record["episode_id"],
                    "num_frames": int(actions.shape[0]),
                }
            )

    (revision_dir / "episodes.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"Finished writing {len(manifest)} episodes to {revision_dir}.", flush=True)


def validate_conversion(revision_dir: Path, preprocessing: dict[str, Any]) -> None:
    print(f"Validating converted cache at {revision_dir}.", flush=True)
    out_h, out_w = preprocessing["image"]["output_size_hw"]
    expected_step = preprocessing["frame_period_ns"]

    action_paths = sorted((revision_dir / "action_decoder").glob("*.zarr"))
    if not action_paths:
        raise ValueError("No zarr episodes were written.")

    for path in action_paths:
        root = zarr.open(str(path), mode="r")
        lengths = {
            key: len(root[key])
            for key in (
                "workspace_rgb",
                "workspace_rgb_timestamps",
                "joint_state_lowdim",
                "joint_state_lowdim_timestamps",
                "joint_action_lowdim",
                "joint_action_lowdim_timestamps",
            )
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Mismatched stream lengths in {path}: {lengths}")

        if root["workspace_rgb"].shape[1:] != (out_h, out_w, 3):
            raise ValueError(f"Unexpected image shape in {path}: {root['workspace_rgb'].shape}")
        for key in ("joint_state_lowdim", "joint_action_lowdim"):
            if root[key].shape[1:] != (ROBOTWIN_ACTION_DIM,):
                raise ValueError(
                    f"Unexpected lowdim shape for {key} in {path}: {root[key].shape}; "
                    f"expected (T, {ROBOTWIN_ACTION_DIM})."
                )

        for ts_key in (
            "workspace_rgb_timestamps",
            "joint_state_lowdim_timestamps",
            "joint_action_lowdim_timestamps",
        ):
            ts = root[ts_key][...]
            if ts.dtype != np.uint64:
                raise ValueError(f"{ts_key} in {path} is {ts.dtype}, expected uint64.")
            diffs = np.diff(ts.astype(np.int64))
            if len(diffs) and np.any(diffs <= 0):
                raise ValueError(f"{ts_key} is not strictly increasing in {path}.")
            if len(diffs) and np.any(diffs != expected_step):
                raise ValueError(
                    f"{ts_key} in {path} is off the native grid "
                    f"(expected step {expected_step} ns == {ROBOTWIN_FPS} Hz, "
                    f"saw {sorted(set(diffs.tolist()))[:5]})."
                )

    metas = sorted((revision_dir / "video_finetune" / "metas").glob("*.txt"))
    videos = sorted((revision_dir / "video_finetune" / "video").glob("*.mp4"))
    if len(metas) != len(videos) or len(metas) != len(action_paths):
        raise ValueError(
            f"Mismatched counts: {len(videos)} mp4, {len(metas)} metas, {len(action_paths)} zarr."
        )
    print(f"Validated {len(action_paths)} action episodes and matching video files.", flush=True)


# --------------------------------------------------------------------------
# T5
# --------------------------------------------------------------------------


def t5_embeddings_missing(revision_dir: Path) -> bool:
    video_dir = revision_dir / "video_finetune"
    metas = sorted((video_dir / "metas").glob("*.txt"))
    video_t5 = sorted((video_dir / "t5_xxl").glob("*.pickle"))
    if len(video_t5) != len(metas):
        print(f"T5 cache incomplete: {len(video_t5)} embeddings for {len(metas)} metas.", flush=True)
        return True
    for path in sorted((revision_dir / "action_decoder").glob("*.zarr")):
        root = zarr.open(str(path), mode="r")
        if "language_embedding" not in root or root["language_embedding"].shape != (1, 512, 1024):
            print(f"T5 cache incomplete for {path.name}.", flush=True)
            return True
    return False


def encode_instructions(
    instructions: list[str], *, text_encoder_config: dict[str, Any], max_length: int = 512
) -> dict[str, tuple[list[np.ndarray], np.ndarray]]:
    """Encode every distinct instruction with a single T5 load.

    so101_pipeline reloads T5 once per source; with 15 RoboTwin tasks that is
    15 model loads, so this batches them behind one load instead.
    """
    import gc

    import torch

    tokenizer, text_encoder = load_t5_components(text_encoder_config)
    try:
        out: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
        for instruction in tqdm(sorted(set(instructions)), desc="Encoding instructions with T5", unit="prompt"):
            batch = tokenizer.batch_encode_plus(
                [instruction],
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_length=True,
                return_offsets_mapping=False,
            )
            input_ids = batch.input_ids.to("cuda:0")
            attn_mask = batch.attention_mask.to("cuda:0")
            with torch.inference_mode():
                encoded = text_encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
                lengths = attn_mask.sum(dim=1).cpu().numpy()
                for b in range(encoded.shape[0]):
                    encoded[b][int(lengths[b]) :] = 0
                padded = encoded.cpu().numpy().astype(np.float16)
            if padded.shape != (1, max_length, 1024):
                raise ValueError(f"Unexpected T5 embedding shape: {padded.shape}")
            trimmed = [padded[b][: int(lengths[b])] for b in range(padded.shape[0])]
            out[instruction] = (trimmed, padded)
        return out
    finally:
        del text_encoder
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def source_for_stem(preprocessing: dict[str, Any], stem: str) -> dict[str, Any]:
    for source in preprocessing["sources"]:
        if stem.startswith(f"{source['stem_prefix']}_"):
            return source
    raise ValueError(f"Could not map episode stem {stem!r} to a preprocessing source.")


def ensure_t5_embeddings(revision_dir: Path, preprocessing: dict[str, Any]) -> None:
    import pickle

    print("Checking T5 embedding cache.", flush=True)
    if not t5_embeddings_missing(revision_dir):
        print("T5 cache complete.", flush=True)
        return

    by_instruction = encode_instructions(
        [source["instruction"] for source in preprocessing["sources"]],
        text_encoder_config=preprocessing["text_encoder"],
    )

    comp = Blosc(cname="lz4", clevel=1, shuffle=Blosc.BITSHUFFLE)
    t5_dir = revision_dir / "video_finetune" / "t5_xxl"
    t5_dir.mkdir(parents=True, exist_ok=True)

    for meta_path in tqdm(
        sorted((revision_dir / "video_finetune" / "metas").glob("*.txt")),
        desc="Writing video T5 pickles",
        unit="meta",
    ):
        trimmed, _ = by_instruction[source_for_stem(preprocessing, meta_path.stem)["instruction"]]
        with (t5_dir / meta_path.with_suffix(".pickle").name).open("wb") as f:
            pickle.dump(trimmed, f)

    for path in tqdm(
        sorted((revision_dir / "action_decoder").glob("*.zarr")),
        desc="Writing zarr T5 embeddings",
        unit="episode",
    ):
        _, padded = by_instruction[source_for_stem(preprocessing, path.stem)["instruction"]]
        root = zarr.open(str(path), mode="r+")
        root.create_dataset(
            "language_embedding",
            shape=padded.shape,
            dtype="float16",
            chunks=padded.shape,
            compressor=comp,
            overwrite=True,
        )[...] = padded
        root.create_dataset(
            "language_embedding_timestamps",
            shape=(1,),
            dtype="uint64",
            chunks=(1,),
            compressor=comp,
            overwrite=True,
        )[...] = np.array([0], dtype=np.uint64)
    print("Finished writing T5 embeddings.", flush=True)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def preprocess_if_needed(config: dict[str, Any]) -> Path:
    raw = require_mapping(config, "preprocessing")
    text_encoder = raw.get("text_encoder") or {}
    model_id = str(text_encoder.get("model_id", "google-t5/t5-large"))
    revision = str(text_encoder.get("revision", "main"))
    print(f"Resolving T5 model commit for {model_id}@{revision}.", flush=True)
    text_encoder_commit_sha = resolve_model_commit_sha(model_id, revision)

    preprocessing = normalize_preprocessing(config, text_encoder_commit_sha=text_encoder_commit_sha)
    records = read_episode_index(Path(preprocessing["source"]["dataset_root"]))
    preprocessing["sources"] = build_sources(preprocessing, records)

    rev, revision_dir, should_preprocess = select_revision(preprocessing, force=get_force(config))
    print(f"Using data revision {rev}: {revision_dir}", flush=True)

    if should_preprocess:
        print("Preprocessing cache miss or force=true; rebuilding this data revision.", flush=True)
        if revision_dir.exists():
            shutil.rmtree(revision_dir)
        revision_dir.mkdir(parents=True)
        convert_dataset(revision_dir, preprocessing, records)
        validate_conversion(revision_dir, preprocessing)
        dump_yaml(revision_dir / "preprocessing.yaml", preprocessing)
    else:
        print("Preprocessing cache hit; reusing converted data revision.", flush=True)
        validate_conversion(revision_dir, preprocessing)

    ensure_t5_embeddings(revision_dir, preprocessing)
    print(f"RoboTwin preprocessing is ready: {revision_dir}.", flush=True)
    return revision_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--preprocess-only",
        action="store_true",
        help="Build/validate the data cache and exit without launching training.",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    revision_dir = preprocess_if_needed(config)
    if args.preprocess_only:
        return
    # Reuses so101_pipeline's launcher wholesale: it only needs
    # `preprocessing.yaml` to contain a `sources` list with `stem_prefix` and
    # `instruction`, which build_sources() guarantees.
    run_training(config, revision_dir)


if __name__ == "__main__":
    main()
