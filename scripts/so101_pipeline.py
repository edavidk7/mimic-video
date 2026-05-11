#!/usr/bin/env python3
import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
import zarr
from huggingface_hub import HfApi, hf_hub_download
from numcodecs import Blosc
from PIL import Image, ImageDraw

NS_PER_SEC = 1_000_000_000
PIPELINE_VERSION = 2


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def model_python() -> Path:
    return repo_root() / "model" / ".venv" / "bin" / "python"


def model_torchrun() -> Path:
    return repo_root() / "model" / ".venv" / "bin" / "torchrun"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping.")
    return data


def dump_yaml(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(data, f, sort_keys=True)


def require_mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Missing required mapping: {key}")
    return value


def normalize_preprocessing(
    config: dict[str, Any],
    *,
    commit_sha: str,
    text_encoder_commit_sha: str,
) -> dict[str, Any]:
    preprocessing = require_mapping(config, "preprocessing")
    source = require_mapping(preprocessing, "source")
    image = require_mapping(preprocessing, "image")
    contact_sheet = preprocessing.get("contact_sheet") or {}
    if not isinstance(contact_sheet, dict):
        raise ValueError("preprocessing.contact_sheet must be a mapping.")
    text_encoder = preprocessing.get("text_encoder") or {}
    if not isinstance(text_encoder, dict):
        raise ValueError("preprocessing.text_encoder must be a mapping.")

    repo_id = source.get("repo_id")
    if not isinstance(repo_id, str) or not repo_id:
        raise ValueError("preprocessing.source.repo_id must be a non-empty string.")

    revision = source.get("revision", "main")
    if not isinstance(revision, str) or not revision:
        raise ValueError("preprocessing.source.revision must be a non-empty string.")

    instruction = preprocessing.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("preprocessing.instruction must be a non-empty string.")

    exclude_episodes = preprocessing.get("exclude_episodes", [])
    if exclude_episodes is None:
        exclude_episodes = []
    if not isinstance(exclude_episodes, list) or not all(isinstance(x, int) for x in exclude_episodes):
        raise ValueError("preprocessing.exclude_episodes must be a list of integer episode ids.")

    crop_xywh = image.get("crop_xywh")
    if not isinstance(crop_xywh, list) or len(crop_xywh) != 4 or not all(isinstance(x, int) for x in crop_xywh):
        raise ValueError("preprocessing.image.crop_xywh must be four integers: [x, y, width, height].")
    if crop_xywh[2] <= 0 or crop_xywh[3] <= 0:
        raise ValueError("preprocessing.image.crop_xywh width and height must be positive.")

    output_size_hw = image.get("output_size_hw", [480, 640])
    if (
        not isinstance(output_size_hw, list)
        or len(output_size_hw) != 2
        or not all(isinstance(x, int) for x in output_size_hw)
    ):
        raise ValueError("preprocessing.image.output_size_hw must be two integers: [height, width].")
    if output_size_hw[0] <= 0 or output_size_hw[1] <= 0:
        raise ValueError("preprocessing.image.output_size_hw values must be positive.")

    text_encoder_model_id = text_encoder.get("model_id", "google-t5/t5-large")
    if not isinstance(text_encoder_model_id, str) or not text_encoder_model_id:
        raise ValueError("preprocessing.text_encoder.model_id must be a non-empty string.")
    text_encoder_revision = text_encoder.get("revision", "main")
    if not isinstance(text_encoder_revision, str) or not text_encoder_revision:
        raise ValueError("preprocessing.text_encoder.revision must be a non-empty string.")

    return {
        "pipeline": {"name": "so101_pipeline", "version": PIPELINE_VERSION},
        "source": {"repo_id": repo_id, "revision": revision, "commit_sha": commit_sha},
        "text_encoder": {
            "model_id": text_encoder_model_id,
            "revision": text_encoder_revision,
            "commit_sha": text_encoder_commit_sha,
        },
        "instruction": instruction.strip(),
        "exclude_episodes": sorted(set(exclude_episodes)),
        "image": {"crop_xywh": crop_xywh, "output_size_hw": output_size_hw},
        "contact_sheet": {"enabled": bool(contact_sheet.get("enabled", False))},
    }


def get_force(config: dict[str, Any]) -> bool:
    return bool(require_mapping(config, "preprocessing").get("force", False))


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def resolve_commit_sha(repo_id: str, revision: str) -> str:
    api = HfApi(token=hf_token())
    info = api.repo_info(repo_id=repo_id, repo_type="dataset", revision=revision)
    if not info.sha:
        raise ValueError(f"Could not resolve a commit SHA for {repo_id}@{revision}.")
    return info.sha


def resolve_model_commit_sha(model_id: str, revision: str) -> str:
    api = HfApi(token=hf_token())
    info = api.repo_info(repo_id=model_id, repo_type="model", revision=revision)
    if not info.sha:
        raise ValueError(f"Could not resolve a commit SHA for {model_id}@{revision}.")
    return info.sha


def revision_base(preprocessing: dict[str, Any]) -> Path:
    return repo_root() / "data" / preprocessing["source"]["repo_id"]


def load_cached_preprocessing(path: Path) -> dict[str, Any] | None:
    cache_path = path / "preprocessing.yaml"
    if not cache_path.exists():
        return None
    return load_yaml(cache_path)


def cached_commit_sha(repo_id: str, revision: str) -> str | None:
    base = repo_root() / "data" / repo_id
    if not base.exists():
        return None
    for path in sorted((p for p in base.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name)):
        cached = load_cached_preprocessing(path)
        if not cached:
            continue
        source = cached.get("source", {})
        if source.get("repo_id") == repo_id and source.get("revision") == revision:
            commit_sha = source.get("commit_sha")
            if isinstance(commit_sha, str) and commit_sha:
                return commit_sha
    return None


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


def download_repo_files(repo_id: str, revision: str) -> Path:
    token = hf_token()
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
    wanted = [
        f
        for f in files
        if f == "README.md"
        or f == "meta/info.json"
        or f == "meta/stats.json"
        or f == "meta/tasks.parquet"
        or f.startswith("meta/episodes/")
        or f.startswith("data/")
        or f.startswith("videos/")
    ]
    root = None
    for filename in wanted:
        path = Path(hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision, token=token))
        root = path.parents[len(Path(filename).parts) - 1]
    if root is None:
        raise ValueError(f"No usable files found in {repo_id}@{revision}.")
    return root


def read_info(dataset_root: Path) -> dict[str, Any]:
    with (dataset_root / "meta" / "info.json").open() as f:
        info = json.load(f)
    features = info.get("features", {})
    if "action" not in features or "observation.state" not in features:
        raise ValueError("Expected LeRobot features 'action' and 'observation.state'.")
    if features["action"].get("shape") != [6] or features["observation.state"].get("shape") != [6]:
        raise ValueError("SO101 pipeline expects 6D action and 6D observation.state.")
    video_keys = [key for key, spec in features.items() if spec.get("dtype") == "video"]
    if len(video_keys) != 1:
        raise ValueError(f"Expected exactly one video feature, found {video_keys}.")
    return info | {"_video_key": video_keys[0]}


def read_episodes(dataset_root: Path) -> pd.DataFrame:
    paths = sorted((dataset_root / "meta" / "episodes").glob("**/*.parquet"))
    if not paths:
        raise ValueError("No episode metadata parquet files found.")
    return pd.concat([pq.read_table(path).to_pandas() for path in paths], ignore_index=True).sort_values(
        "episode_index"
    )


def read_tasks(dataset_root: Path) -> dict[int, str]:
    tasks_path = dataset_root / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        return {}
    df = pq.read_table(tasks_path).to_pandas().reset_index()
    return {int(row["task_index"]): str(row["task"]) for _, row in df.iterrows()}


def read_data_file(dataset_root: Path, file_index: int) -> pd.DataFrame:
    path = dataset_root / "data" / "chunk-000" / f"file-{file_index:03d}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return pq.read_table(path).to_pandas()


def validate_crop(crop_xywh: list[int], source_hw: tuple[int, int]) -> None:
    x, y, w, h = crop_xywh
    source_h, source_w = source_hw
    if x < 0 or y < 0 or x + w > source_w or y + h > source_h:
        raise ValueError(f"Crop {crop_xywh} is outside source image size {(source_h, source_w)}.")


def process_frame(frame: av.VideoFrame, crop_xywh: list[int], output_size_hw: list[int]) -> np.ndarray:
    x, y, w, h = crop_xywh
    out_h, out_w = output_size_hw
    img = frame.to_image().convert("RGB").crop((x, y, x + w, y + h))
    img = img.resize((out_w, out_h), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def read_episode_frames(
    video_path: Path,
    *,
    start_frame: int,
    local_frame_indices: np.ndarray,
    crop_xywh: list[int],
    output_size_hw: list[int],
) -> np.ndarray:
    requested = {int(start_frame + idx): i for i, idx in enumerate(local_frame_indices)}
    if not requested:
        raise ValueError("No requested frames.")
    max_requested = max(requested)
    frames: np.ndarray | None = None
    found = np.zeros(len(requested), dtype=bool)

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        validate_crop(crop_xywh, (stream.height, stream.width))
        for frame_idx, frame in enumerate(container.decode(video=0)):
            if frame_idx in requested:
                if frames is None:
                    out_h, out_w = output_size_hw
                    frames = np.empty((len(requested), out_h, out_w, 3), dtype=np.uint8)
                frames[requested[frame_idx]] = process_frame(frame, crop_xywh, output_size_hw)
                found[requested[frame_idx]] = True
            if frame_idx >= max_requested:
                break

    if frames is None or not found.all():
        raise ValueError(f"Failed to decode all requested frames from {video_path}.")
    return frames


def write_video(path: Path, frames: np.ndarray, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    codecs = ("libx264", "mpeg4")
    last_error: Exception | None = None
    for codec in codecs:
        try:
            with av.open(str(path), mode="w") as container:
                stream = container.add_stream(codec, rate=fps)
                stream.width = int(frames.shape[2])
                stream.height = int(frames.shape[1])
                stream.pix_fmt = "yuv420p"
                for arr in frames:
                    frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            return
        except Exception as exc:  # pragma: no cover - depends on system codecs
            last_error = exc
            if path.exists():
                path.unlink()
    raise RuntimeError(f"Could not write {path} with available codecs.") from last_error


def write_zarr_episode(
    path: Path,
    *,
    frames: np.ndarray,
    timestamps_ns: np.ndarray,
    joint_state: np.ndarray,
    joint_action: np.ndarray,
    instruction: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    comp = Blosc(cname="lz4", clevel=1, shuffle=Blosc.BITSHUFFLE)
    t_img = min(65, len(timestamps_ns))
    t_ld = min(1024, len(timestamps_ns))
    root = zarr.open(str(path), mode="w")

    root.create_dataset("workspace_rgb", shape=frames.shape, dtype=np.uint8, chunks=(t_img, *frames.shape[1:]), compressor=comp)[
        ...
    ] = frames
    root.create_dataset("workspace_rgb_timestamps", shape=timestamps_ns.shape, dtype="uint64", chunks=timestamps_ns.shape)[
        ...
    ] = timestamps_ns

    root.create_dataset(
        "joint_state_lowdim",
        shape=joint_state.shape,
        dtype=np.float32,
        chunks=(t_ld, *joint_state.shape[1:]),
        compressor=comp,
    )[...] = joint_state
    root.create_dataset("joint_state_lowdim_timestamps", shape=timestamps_ns.shape, dtype="uint64", chunks=timestamps_ns.shape)[
        ...
    ] = timestamps_ns

    root.create_dataset(
        "joint_action_lowdim",
        shape=joint_action.shape,
        dtype=np.float32,
        chunks=(t_ld, *joint_action.shape[1:]),
        compressor=comp,
    )[...] = joint_action
    root.create_dataset("joint_action_lowdim_timestamps", shape=timestamps_ns.shape, dtype="uint64", chunks=timestamps_ns.shape)[
        ...
    ] = timestamps_ns

    root.create_dataset("language_instruction", shape=(1,), dtype=bytes, chunks=(1,), compressor=comp)[...] = np.array(
        [instruction.encode("utf-8")]
    )
    root.create_dataset("language_instruction_timestamps", shape=(1,), dtype="uint64", chunks=(1,), compressor=comp)[
        ...
    ] = np.array([0], dtype=np.uint64)


def make_contact_sheet(
    path: Path,
    dataset_root: Path,
    episodes: pd.DataFrame,
    *,
    crop_xywh: list[int],
    output_size_hw: list[int],
    fps: int,
) -> None:
    thumbs: list[Image.Image] = []
    for _, episode in episodes.iterrows():
        video_file_idx = int(episode["videos/observation.images.front/file_index"])
        start_frame = round(float(episode["videos/observation.images.front/from_timestamp"]) * fps)
        length = int(episode["length"])
        for frac in (0.0, 0.5, 0.95):
            local_idx = int(round((length - 1) * frac))
            video_path = dataset_root / "videos" / "observation.images.front" / "chunk-000" / f"file-{video_file_idx:03d}.mp4"
            frame_arr = read_episode_frames(
                video_path,
                start_frame=start_frame,
                local_frame_indices=np.array([local_idx], dtype=np.int64),
                crop_xywh=crop_xywh,
                output_size_hw=output_size_hw,
            )[0]
            img = Image.fromarray(frame_arr).resize((320, 240))
            draw = ImageDraw.Draw(img)
            label = f"ep{int(episode['episode_index'])} {frac:.2f}"
            draw.rectangle((0, 0, 120, 22), fill=(255, 255, 255))
            draw.text((4, 4), label, fill=(0, 0, 0))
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


def convert_dataset(revision_dir: Path, preprocessing: dict[str, Any]) -> None:
    source = preprocessing["source"]
    dataset_root = download_repo_files(source["repo_id"], source["revision"])
    info = read_info(dataset_root)
    episodes = read_episodes(dataset_root)
    read_tasks(dataset_root)

    excluded = set(preprocessing["exclude_episodes"])
    selected = episodes[~episodes["episode_index"].isin(excluded)].copy()
    if selected.empty:
        raise ValueError("All episodes were excluded.")

    fps = int(info["fps"])
    crop_xywh = preprocessing["image"]["crop_xywh"]
    output_size_hw = preprocessing["image"]["output_size_hw"]
    if output_size_hw != [480, 640]:
        raise ValueError("The current Cosmos training path requires preprocessing.image.output_size_hw: [480, 640].")

    if preprocessing["contact_sheet"]["enabled"]:
        make_contact_sheet(
            revision_dir / "contact_sheet.jpg",
            dataset_root,
            selected,
            crop_xywh=crop_xywh,
            output_size_hw=output_size_hw,
            fps=fps,
        )

    data_cache: dict[int, pd.DataFrame] = {}
    video_dir = revision_dir / "video_finetune"
    action_dir = revision_dir / "action_decoder"
    (video_dir / "video").mkdir(parents=True, exist_ok=True)
    (video_dir / "metas").mkdir(parents=True, exist_ok=True)
    action_dir.mkdir(parents=True, exist_ok=True)

    for _, episode in selected.iterrows():
        episode_idx = int(episode["episode_index"])
        data_file_idx = int(episode["data/file_index"])
        video_file_idx = int(episode["videos/observation.images.front/file_index"])
        data_file = data_cache.setdefault(data_file_idx, read_data_file(dataset_root, data_file_idx))
        rows = data_file[data_file["episode_index"] == episode_idx].sort_values("frame_index")
        if rows.empty:
            raise ValueError(f"No rows for episode {episode_idx}.")

        local_frame_indices = rows["frame_index"].to_numpy(dtype=np.int64)
        start_frame = round(float(episode["videos/observation.images.front/from_timestamp"]) * fps)
        video_path = dataset_root / "videos" / "observation.images.front" / "chunk-000" / f"file-{video_file_idx:03d}.mp4"
        frames = read_episode_frames(
            video_path,
            start_frame=start_frame,
            local_frame_indices=local_frame_indices,
            crop_xywh=crop_xywh,
            output_size_hw=output_size_hw,
        )

        timestamps_ns = np.rint(rows["timestamp"].to_numpy(dtype=np.float64) * NS_PER_SEC).astype(np.uint64)
        joint_state = np.stack(rows["observation.state"].to_numpy()).astype(np.float32)
        joint_action = np.stack(rows["action"].to_numpy()).astype(np.float32)

        stem = f"episode_{episode_idx:06d}"
        write_video(video_dir / "video" / f"{stem}.mp4", frames, fps=fps)
        (video_dir / "metas" / f"{stem}.txt").write_text(preprocessing["instruction"] + "\n")
        write_zarr_episode(
            action_dir / f"{stem}.zarr",
            frames=frames,
            timestamps_ns=timestamps_ns,
            joint_state=joint_state,
            joint_action=joint_action,
            instruction=preprocessing["instruction"],
        )


def validate_conversion(revision_dir: Path) -> None:
    action_paths = sorted((revision_dir / "action_decoder").glob("*.zarr"))
    if not action_paths:
        raise ValueError("No zarr episodes were written.")
    for path in action_paths:
        root = zarr.open(str(path), mode="r")
        lengths = {
            "workspace_rgb": len(root["workspace_rgb"]),
            "joint_state_lowdim": len(root["joint_state_lowdim"]),
            "joint_action_lowdim": len(root["joint_action_lowdim"]),
            "workspace_rgb_timestamps": len(root["workspace_rgb_timestamps"]),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Mismatched lengths in {path}: {lengths}")
        if root["workspace_rgb"].shape[1:] != (480, 640, 3):
            raise ValueError(f"Unexpected image shape in {path}: {root['workspace_rgb'].shape}")
        if root["joint_state_lowdim"].shape[1:] != (6,) or root["joint_action_lowdim"].shape[1:] != (6,):
            raise ValueError(f"Unexpected lowdim shape in {path}.")
        ts = root["workspace_rgb_timestamps"][...]
        if ts.dtype != np.uint64 or np.any(np.diff(ts) <= 0):
            raise ValueError(f"Timestamps are not strictly increasing uint64 values in {path}.")

    metas = sorted((revision_dir / "video_finetune" / "metas").glob("*.txt"))
    videos = sorted((revision_dir / "video_finetune" / "video").glob("*.mp4"))
    if len(metas) != len(videos) or len(metas) != len(action_paths):
        raise ValueError("Video finetune and action decoder outputs do not have matching episode counts.")


def run_command(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def python_env() -> dict[str, str]:
    env = os.environ.copy()
    model_path = str(repo_root() / "model")
    env["PYTHONPATH"] = model_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def load_t5_components(text_encoder_config: dict[str, Any]):
    import torch

    model_path = str(repo_root() / "model")
    if model_path not in sys.path:
        sys.path.insert(0, model_path)

    from transformers import T5EncoderModel, T5TokenizerFast

    if not torch.cuda.is_available():
        raise RuntimeError("SO101 prompt preprocessing expects an NVIDIA GPU for the T5 encoder.")

    model_id = text_encoder_config["model_id"]
    revision = text_encoder_config["revision"]
    cache_dir = repo_root() / "model" / "checkpoints" / "text_encoder" / "hf-cache"
    offload_dir = Path("/tmp/mimic-video-t5-offload")
    offload_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading T5 tokenizer from {model_id}@{revision}.", flush=True)
    tokenizer = T5TokenizerFast.from_pretrained(model_id, revision=revision, cache_dir=str(cache_dir))
    print(f"Loading T5 encoder from {model_id}@{revision}.", flush=True)
    text_encoder = T5EncoderModel.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(cache_dir),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map={"": 0},
        max_memory={0: "44GiB", "cpu": "20GiB"},
        offload_folder=str(offload_dir),
        offload_state_dict=True,
        use_safetensors=True,
    )
    text_encoder.eval()
    return tokenizer, text_encoder


def encode_instruction(
    instruction: str,
    *,
    text_encoder_config: dict[str, Any],
    max_length: int = 512,
) -> tuple[list[np.ndarray], np.ndarray]:
    import gc
    import torch

    tokenizer, text_encoder = load_t5_components(text_encoder_config)
    try:
        batch_encoding = tokenizer.batch_encode_plus(
            [instruction],
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_length=True,
            return_offsets_mapping=False,
        )
        input_ids = batch_encoding.input_ids.to("cuda:0")
        attn_mask = batch_encoding.attention_mask.to("cuda:0")

        with torch.inference_mode():
            encoded_text = text_encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
            lengths = attn_mask.sum(dim=1).cpu().numpy()
            for batch_id in range(encoded_text.shape[0]):
                encoded_text[batch_id][int(lengths[batch_id]) :] = 0
            padded = encoded_text.cpu().numpy().astype(np.float16)
        trimmed = [padded[batch_id][: int(lengths[batch_id])] for batch_id in range(padded.shape[0])]
        if padded.shape != (1, max_length, 1024):
            raise ValueError(f"Unexpected T5 embedding shape: {padded.shape}")
        return trimmed, padded
    finally:
        del text_encoder
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def t5_embeddings_missing(revision_dir: Path) -> bool:
    video_dir = revision_dir / "video_finetune"
    metas = sorted((video_dir / "metas").glob("*.txt"))
    video_t5 = sorted((video_dir / "t5_xxl").glob("*.pickle"))
    if len(video_t5) != len(metas):
        return True

    zarr_paths = sorted((revision_dir / "action_decoder").glob("*.zarr"))
    for path in zarr_paths:
        root = zarr.open(str(path), mode="r")
        if "language_embedding" not in root or root["language_embedding"].shape != (1, 512, 1024):
            return True
    return False


def write_t5_embeddings(revision_dir: Path, trimmed: list[np.ndarray], padded: np.ndarray) -> None:
    comp = Blosc(cname="lz4", clevel=1, shuffle=Blosc.BITSHUFFLE)

    t5_dir = revision_dir / "video_finetune" / "t5_xxl"
    t5_dir.mkdir(parents=True, exist_ok=True)
    for meta_path in sorted((revision_dir / "video_finetune" / "metas").glob("*.txt")):
        with (t5_dir / meta_path.with_suffix(".pickle").name).open("wb") as f:
            pickle.dump(trimmed, f)

    for path in sorted((revision_dir / "action_decoder").glob("*.zarr")):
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


def ensure_t5_embeddings(revision_dir: Path, preprocessing: dict[str, Any]) -> None:
    if not t5_embeddings_missing(revision_dir):
        return

    print("Encoding YAML instruction with T5 for video and action caches.", flush=True)
    trimmed, padded = encode_instruction(
        preprocessing["instruction"],
        text_encoder_config=preprocessing["text_encoder"],
    )
    write_t5_embeddings(revision_dir, trimmed, padded)


def resolve_video_experiment(name: str) -> str:
    if name.startswith("v2w_"):
        return name
    return f"v2w_{name}_lora_rank256_lr1.778e-04_bsz32"


def resolve_action_experiment(name: str) -> str:
    if name.startswith("w2a_"):
        return name
    return f"w2a_{name}_v2w_pretrained_cosmos_lr1.000e-04_layer20_bsz1"


def train_env() -> dict[str, str]:
    env = python_env()
    env.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    env.setdefault("NVTE_FUSED_ATTN", "0")
    env["IMAGINAIRE_OUTPUT_ROOT"] = str(Path("/tmp/mimic-video-so101-smoke").resolve())
    return env


def run_training(config: dict[str, Any], revision_dir: Path) -> None:
    training = require_mapping(config, "training")
    video_cfg = training.get("video_finetune") or {}
    action_cfg = training.get("action_decoder") or {}
    if not isinstance(video_cfg, dict) or not isinstance(action_cfg, dict):
        raise ValueError("training.video_finetune and training.action_decoder must be mappings.")

    common = [
        "trainer.max_iter=1",
        "trainer.logging_iter=1",
        "trainer.run_validation=False",
        "trainer.validation_iter=999999999",
        "checkpoint.save_iter=0",
        "dataloader_train.batch_size=1",
        "dataloader_train.num_workers=0",
        "dataloader_train.persistent_workers=False",
        "dataloader_train.prefetch_factor=null",
    ]
    if video_cfg.get("enabled", False):
        exp = resolve_video_experiment(str(video_cfg.get("experiment", "so101")))
        max_iter = int(video_cfg.get("smoke_max_iter", 1))
        overrides = [
            f"experiment={exp}",
            f"video_dataset_train.dataset_dir={revision_dir / 'video_finetune'}",
            f"video_dataset_val.dataset_dir={revision_dir / 'video_finetune'}",
            f"trainer.max_iter={max_iter}",
            f"job.project={video_cfg.get('wandb_project', 'rl-mimic-backbone')}",
            f"job.name={exp}_smoke",
            "job.group=so101_smoke",
            "trainer.callbacks.wandb.enabled=True",
            *common[1:],
        ]
        run_train_command(overrides, dryrun=True)
        run_train_command(overrides, dryrun=False)

    if action_cfg.get("enabled", False):
        exp = resolve_action_experiment(str(action_cfg.get("experiment", "so101")))
        max_iter = int(action_cfg.get("smoke_max_iter", 1))
        overrides = [
            f"experiment={exp}",
            f"data_config.data_dir_override={revision_dir / 'action_decoder'}",
            f"trainer.max_iter={max_iter}",
            f"job.project={action_cfg.get('wandb_project', 'rl-mimic-idm')}",
            f"job.name={exp}_smoke",
            "job.group=so101_smoke",
            "trainer.callbacks.wandb.enabled=True",
            *common[1:],
        ]
        run_train_command(overrides, dryrun=True)
        run_train_command(overrides, dryrun=False)


def run_train_command(overrides: list[str], *, dryrun: bool) -> None:
    if dryrun:
        cmd = [
            str(model_python()),
            "-m",
            "scripts.train",
            "--config=cosmos_predict2/configs/config.py",
            "--dryrun",
            "--",
            *overrides,
        ]
    else:
        cmd = [
            str(model_torchrun()),
            "--nproc_per_node=1",
            "-m",
            "scripts.train",
            "--config=cosmos_predict2/configs/config.py",
            "--",
            *overrides,
        ]
    run_command(cmd, cwd=repo_root() / "model", env=train_env())


def preprocess_if_needed(config: dict[str, Any]) -> Path:
    raw_preprocessing = require_mapping(config, "preprocessing")
    source = require_mapping(raw_preprocessing, "source")
    text_encoder = raw_preprocessing.get("text_encoder") or {}
    if not isinstance(text_encoder, dict):
        raise ValueError("preprocessing.text_encoder must be a mapping.")

    repo_id = str(source["repo_id"])
    source_revision = str(source.get("revision", "main"))
    try:
        commit_sha = resolve_commit_sha(repo_id, source_revision)
    except Exception:
        commit_sha = cached_commit_sha(repo_id, source_revision)
        if commit_sha is None:
            raise
        print(f"Using cached HF dataset commit for {repo_id}@{source_revision}: {commit_sha}", flush=True)
    text_encoder_model_id = str(text_encoder.get("model_id", "google-t5/t5-large"))
    text_encoder_revision = str(text_encoder.get("revision", "main"))
    text_encoder_commit_sha = resolve_model_commit_sha(text_encoder_model_id, text_encoder_revision)
    preprocessing = normalize_preprocessing(
        config,
        commit_sha=commit_sha,
        text_encoder_commit_sha=text_encoder_commit_sha,
    )
    revision, revision_dir, should_preprocess = select_revision(preprocessing, force=get_force(config))

    print(f"Using data revision {revision}: {revision_dir}", flush=True)
    if should_preprocess:
        if revision_dir.exists():
            shutil.rmtree(revision_dir)
        revision_dir.mkdir(parents=True)
        convert_dataset(revision_dir, preprocessing)
        validate_conversion(revision_dir)
        dump_yaml(revision_dir / "preprocessing.yaml", preprocessing)
    else:
        validate_conversion(revision_dir)
    ensure_t5_embeddings(revision_dir, preprocessing)
    return revision_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config = load_yaml(args.config)
    revision_dir = preprocess_if_needed(config)
    run_training(config, revision_dir)


if __name__ == "__main__":
    main()
