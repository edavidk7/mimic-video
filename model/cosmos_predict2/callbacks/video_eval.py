from __future__ import annotations

import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from cosmos_predict2.data.dataset_video import _stable_hash_int
from imaginaire.auxiliary.text_encoder import CosmosTextEncoderConfig
from imaginaire.utils import distributed, log
from imaginaire.utils.callback import Callback
from imaginaire.utils.io import save_image_or_video
from scripts.fuse_lora_ckpt import fuse_ckpt

try:
    from decord import VideoReader, cpu
except ImportError:
    VideoReader = None
    cpu = None

_VAL_HASH_DENOM = 10_000


class VideoEvalCallback(Callback):
    def __init__(
        self,
        fuse_lora: bool,
        enabled: bool = False,
        eval_video_dir: str | None = None,
        prompt: str | None = None,
        val_ratio: float = 0.0,
        hf_repo_id: str | None = None,
        episode_stem: str | None = None,
        episode_index: int | None = None,
        seed_start_frame: int = 0,
        num_seed_frames: int = 5,
        seed: int = 0,
        guidance: float = 7.0,
        num_sampling_step: int = 35,
    ):
        self._fuse_lora = fuse_lora
        self._enabled = enabled
        self._eval_video_dir = eval_video_dir
        self._prompt = prompt or ""
        self._val_ratio = val_ratio
        self._hf_repo_id = hf_repo_id
        self._episode_stem = episode_stem
        self._episode_index = episode_index
        self._seed_start_frame = seed_start_frame
        self._num_seed_frames = num_seed_frames
        self._seed = seed
        self._guidance = guidance
        self._num_sampling_step = num_sampling_step

    @distributed.rank0_only
    def on_save_checkpoint_success(
        self, iteration: int = 0, elapsed_time: float = 0, checkpoint_path: str | None = None
    ) -> None:
        if self._fuse_lora:
            checkpoint_path = fuse_ckpt(checkpoint_path)

    def on_validation_end(self, model, iteration: int = 0) -> None:
        if self._enabled and distributed.is_rank0():
            self._generate_and_log(model, iteration)
        distributed.barrier()

    def _episode_basename(self) -> str:
        if self._episode_stem:
            return self._episode_stem if self._episode_stem.endswith(".mp4") else f"{self._episode_stem}.mp4"
        if self._episode_index is None:
            raise ValueError(
                "video_eval.enabled=true requires training.video_finetune.eval_video.episode_stem "
                "or episode_index."
            )
        return f"episode_{self._episode_index:06d}.mp4"

    def _resolve_video_path(self) -> str:
        if self._eval_video_dir is None:
            raise ValueError("video_eval.enabled=true requires eval_video_dir.")

        basename = self._episode_basename()
        if _stable_hash_int(basename) % _VAL_HASH_DENOM >= round(self._val_ratio * _VAL_HASH_DENOM):
            raise ValueError(
                f"{basename} is not in the validation split for val_ratio={self._val_ratio}. "
                "Pick an episode whose filename belongs to the validation hash split."
            )

        video_path = os.path.join(self._eval_video_dir, "video", basename)
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Validation eval video does not exist: {video_path}")
        return video_path

    def _load_prompt_embedding(self, video_path: str) -> torch.Tensor:
        t5_path = os.path.join(
            self._eval_video_dir,
            "t5_xxl",
            os.path.basename(video_path).replace(".mp4", ".pickle"),
        )
        if not os.path.exists(t5_path):
            raise FileNotFoundError(f"Validation eval T5 embedding does not exist: {t5_path}")

        with open(t5_path, "rb") as f:
            embedding_raw = pickle.load(f)
        if not isinstance(embedding_raw, list) or len(embedding_raw) != 1:
            raise ValueError(f"Unexpected T5 embedding format in {t5_path}")

        embedding = embedding_raw[0]
        if not isinstance(embedding, np.ndarray) or embedding.ndim != 2:
            raise ValueError(f"Unexpected T5 embedding array shape in {t5_path}")
        if embedding.shape[0] < CosmosTextEncoderConfig.NUM_TOKENS:
            embedding = np.concatenate(
                [
                    embedding,
                    np.zeros(
                        (
                            CosmosTextEncoderConfig.NUM_TOKENS - embedding.shape[0],
                            CosmosTextEncoderConfig.EMBED_DIM,
                        ),
                        dtype=np.float32,
                    ),
                ],
                axis=0,
            )
        embedding = torch.from_numpy(embedding).unsqueeze(0)
        return embedding

    def _load_seed_video(self, video_path: str, num_video_frames: int) -> torch.Tensor:
        if VideoReader is None or cpu is None:
            raise ImportError("decord is required for validation video decoding. Install the Linux/CUDA extra to use it.")
        if self._seed_start_frame < 0:
            raise ValueError("eval_video.seed_start_frame must be non-negative.")
        if self._num_seed_frames not in {1, 5}:
            raise ValueError("eval_video.num_seed_frames must be 1 or 5.")

        reader = VideoReader(video_path, ctx=cpu(0), num_threads=0)
        end_frame = self._seed_start_frame + self._num_seed_frames
        if len(reader) < end_frame:
            raise ValueError(
                f"{video_path} has {len(reader)} frames, "
                f"but seed window [{self._seed_start_frame}:{end_frame}] was requested."
            )

        frames = reader.get_batch(np.arange(self._seed_start_frame, end_frame)).asnumpy()
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
        if video.shape[-2:] != (480, 640):
            video = F.interpolate(
                video.float(),
                size=(480, 640),
                mode="bilinear",
                align_corners=False,
            ).to(torch.uint8)

        padded = torch.empty(num_video_frames, 3, 480, 640, dtype=torch.uint8)
        padded[: self._num_seed_frames] = video
        padded[self._num_seed_frames :] = video[-1]
        return padded.permute(1, 0, 2, 3).unsqueeze(0)

    @torch.no_grad()
    def _generate_and_log(self, model, iteration: int) -> None:
        video_path = self._resolve_video_path()
        pipe = model.pipe
        num_video_frames = pipe.tokenizer.get_pixel_num_frames(pipe.config.state_t)
        seed_video = self._load_seed_video(video_path, num_video_frames)
        prompt_embedding = self._load_prompt_embedding(video_path)
        num_latent_conditional_frames = pipe.tokenizer.get_latent_num_frames(self._num_seed_frames)

        output_dir = os.path.join(self.config.job.path_local, "video_eval")
        os.makedirs(output_dir, exist_ok=True)
        basename = os.path.basename(video_path).replace(".mp4", "")
        output_path = os.path.join(output_dir, f"iter_{iteration:09d}_{basename}.mp4")

        log.info(
            f"Generating validation video from {video_path} frames "
            f"[{self._seed_start_frame}:{self._seed_start_frame + self._num_seed_frames}]"
        )
        video = pipe.generate_video(
            vid_input=seed_video,
            num_latent_conditional_frames=num_latent_conditional_frames,
            prompt=self._prompt,
            prompt_embedding=prompt_embedding,
            guidance=self._guidance,
            num_sampling_step=self._num_sampling_step,
            seed=self._seed,
        )
        save_image_or_video(video, output_path, fps=10)
        log.success(f"Saved validation video eval: {output_path}")

        if wandb.run is not None:
            wandb.log(
                {
                    "video_eval/generated": wandb.Video(output_path, fps=10, format="mp4"),
                    "video_eval/episode_stem": basename,
                    "video_eval/episode_index": self._episode_index,
                    "video_eval/seed_start_frame": self._seed_start_frame,
                },
                step=iteration,
            )
