# RoboTwin Pipeline

RoboTwin 2.0 (`aloha-agilex`, `randomized_500`, 15-task subset) adaptation of
the two-stage mimic-video training path. This is the RoboTwin analogue of
[`SO101_PIPELINE.md`](SO101_PIPELINE.md); read that first for the general
mechanics, then this document for what differs.

## Entry Point

```bash
python scripts/robotwin_pipeline.py --config configs/robotwin/<name>.yaml
# or, cache-only:
python scripts/robotwin_pipeline.py --config configs/robotwin/<name>.yaml --preprocess-only
```

Shipped configs:

| Config | What it does |
| --- | --- |
| `configs/robotwin/smoke.yaml` | 2 tasks x 4 episodes, both stages in Hydra `--dryrun`. |
| `configs/robotwin/video_finetune.yaml` | Stage 1: LoRA r256 finetune of the Cosmos 2B video DiT on all 15 tasks. |
| `configs/robotwin/idm_train.yaml` | Stage 2: `World2ActionDIT` IDM against a frozen fused backbone. |

`scripts/robotwin_pipeline.py` reuses `scripts/so101_pipeline.py` wholesale for
the training-launch half (`run_training`, the Hydra override builders,
`write_zarr_episode`, `write_video`, `load_t5_components`). Only the reader is
RoboTwin-specific. so101 itself was not modified.

## Source Data

```
<dataset_root>/episodes/<episode_id>.npz
<dataset_root>/frames/<task>/<embodiment>/<subset>/<episode_id>/NNNNNN.jpg
<dataset_root>/archives/<task>.tar          # tars of the above; no raw HDF5
```

Verified facts about
`/mnt/personal/korcadav/video2vla/data/robotwin2_video2vla_randomized500_wide`:

* **7379 episodes**, 15 tasks (500 each except `beat_block_hammer` 498,
  `put_object_cabinet` 403, `scan_object` 478).
* **Episode length: min 77, mean 207.5, max 1085 frames** (~1.53M frames
  total). *This corrects an earlier estimate of 133/144/203 — the real spread
  is much wider and the horizon choices below account for it.*
* `actions` is `float32 (T, 14)`, bimanual joint space, absolute, grippers at
  indices 6 and 13. `action_type == "joint"` for every episode.
* One action per camera frame; `len(image_paths) == len(actions)`.
* JPEGs are **640x352 (WxH)**.
* The npz carries **no proprioceptive state**.

## Cache Layout

```
data/robotwin/<dataset_name>/<revision>/
  preprocessing.yaml            # canonical cache key; any change -> new revision
  episodes.json                 # stem -> {task, episode_id, num_frames}
  contact_sheet_sourceNNN.jpg   # optional
  video_finetune/
    video/sourceNNN_<task>_episode_NNNNNN.mp4
    metas/sourceNNN_<task>_episode_NNNNNN.txt
    t5_xxl/sourceNNN_<task>_episode_NNNNNN.pickle
  action_decoder/
    sourceNNN_<task>_episode_NNNNNN.zarr
```

Per-episode zarr:

```
workspace_rgb                   uint8,   (T, 480, 640, 3)
workspace_rgb_timestamps        uint64,  (T,)
joint_state_lowdim              float32, (T, 14)
joint_state_lowdim_timestamps   uint64,  (T,)
joint_action_lowdim             float32, (T, 14)
joint_action_lowdim_timestamps  uint64,  (T,)
language_instruction            bytes,   (1,)
language_instruction_timestamps uint64,  (1,)
language_embedding              float16, (1, 512, 1024)
language_embedding_timestamps   uint64,  (1,)
```

RoboTwin has no HF commit SHA, so the cache key uses a content fingerprint:
sha256 over sorted `name:size` pairs of `episodes/*.npz`, plus the episode
count. It deliberately ignores mtime so a timestamp-only rsync does not
invalidate a multi-hour conversion.

## Decisions

### Resolution: letterbox, not stretch

Source is 640x352 (aspect 1.818); the Cosmos path needs 480x640 (aspect
1.333). `CosmosProcessImage` calls `torchvision.transforms.Resize((H, W))`,
which with a 2-tuple is a **non-aspect-preserving stretch** — it would squash
the scene vertically by 36%, a distortion the pretrained video DiT has never
seen.

The converter therefore letterboxes: aspect-preserving scale (here a no-op,
since the width already matches) plus 64 rows of black padding at the top and
bottom. Because the zarr already holds exactly 480x640, the downstream
`CosmosProcessImage` resize is a no-op and introduces nothing.

`preprocessing.image.mode` also accepts `stretch` and `crop` (centre-crop to
4:3, discarding ~26% of the horizontal field of view) for ablations.
`output_size_hw` still hard-raises on anything but `[480, 640]`, matching
so101, because `train_datasets[...].video_size`, `policy_io.img_resize_sizes`
and the VAE all assume it.

### Proprioception: absent, and made explicit

The npz has no state, and **no raw RoboTwin HDF5 exists on this filesystem** —
`find /mnt/personal/korcadav -name '*.hdf5'` returns nothing, `data/robotwin2`
is empty, and `archives/*.tar` contain only the same npz + jpg files. So the
`qpos` route the raw converter (`scripts/robotwin_raw_to_video2vla_npz.py`)
could have taken is not available without re-downloading the upstream zips.

`preprocessing.state_source` is therefore **required with no default**:

| Value | Behaviour |
| --- | --- |
| `zeros` | All-zero `joint_state_lowdim`. **Shipped default.** Shapes unchanged, so the 14-dim contract and the VARIANCE normalizer still work (the normalizer maps `std < 1e-5` to scale 1.0). |
| `previous_action` | `state[t] = actions[t-1]`, `state[0] = actions[0]`. Opt-in; see the warning below. |
| `hdf5_qpos` | Raises `NotImplementedError` with instructions. |

**Why `zeros` and not `previous_action`.** On ALOHA joint-position control the
command at `t-1` is roughly the pose reached at `t`, so `previous_action` looks
like the honest stand-in — and structurally it is, since it is derived only
from actions strictly before `t`. But measured on this export (37 episodes
sampled across all 15 tasks):

* **31.6% of consecutive action vectors are bit-identical**
* mean per-step change is **0.0077 rad**

So `actions[t-1]` equals or nearly equals `actions[t]` most of the time, making
the first steps of the predicted chunk almost free. That is exactly the
proprio-shortcut failure mode the so101 IDM configs warn about. `previous_action`
remains implemented and documented; if you enable it, keep
`model.obs_dropout >= 0.35` and **confirm that raising obs_dropout degrades
validation loss**. If it does not, the decoder is ignoring the video
cross-attention and the run is meaningless.

### Rate and timestamps

RoboTwin is 10 Hz for both streams
(`benchmarks/robotwin/configs/robotwin.yaml`: `action_hz: 10.0`,
`image_fps: 10.0`), which is also the rate the Cosmos backbone is pretrained
on, so **no resampling happens anywhere in this pipeline**.

Timestamps are synthesized as `i * 100_000_000` ns. `1e9 / 10` is an exact
integer so there is no rounding drift; the converter refuses any `fps` that
does not divide 1e9. Unlike so101 — where lowdim stays at the 30 Hz source rate
while video is subsampled to 10 Hz — video and lowdim here **share one
timestamp grid**. `preprocessing.fps` must be 10; anything else raises rather
than silently mis-timing the cache.

### Horizons

`policy_io/robotwin.yaml`:

| Stream | Horizon | Duration |
| --- | --- | --- |
| `obs.workspace_rgb` | 5 | 0.5 s history |
| `action.workspace_rgb` | 36 | 3.6 s lookahead |
| `obs.joint_state_lowdim` | 1 | - |
| `action.joint_action_lowdim` | 30 | 3.0 s lookahead |

`5 + 36 = 41` and `(state_t - 1) * 4 + 1 == 41` gives **`state_t = 11`**, set as
`model.video_pipe_state_t` in the IDM config and `video_model.state_t` in the
video config; `train_datasets["robotwin"].num_frames` is 41 to match.

The 30-step action chunk sits strictly inside the 3.6 s video window, so every
predicted action is covered by video context the decoder can actually
cross-attend to. The parent repo's RoboTwin policy uses 24 actions at 10 Hz
(2.4 s); 30 is a mild extension that still fits inside the shortest retained
episode (41 frames = 4.1 s). Episodes shorter than `min_episode_frames`
(default 41) are dropped — with the real length distribution (min 77) that
currently drops nothing, but it guards against a future export with short
episodes.

`max_horizon` is 61 (not 31) so a longer-horizon `policy_io` variant can be
added later without changing the net shape.

### Language: one T5 embedding per task

`preprocessing.instruction_source`:

* `task_config` (default) — reads `dataset.default_instruction` from
  `benchmarks/robotwin/configs/randomized500_15_task_subset/<task>*.yaml`.
* `npz_language` — the npz `language` field, which is just the task name with
  underscores replaced by spaces ("adjust bottle"). Much weaker conditioning.
* `explicit` — a task -> instruction map in the YAML.

`preprocessing.instructions` acts as an override map on top of `task_config`.
`stack_blocks_two` has no `default_instruction` in its task yaml, so the
shipped configs supply one; any other task missing it warns loudly and falls
back to the npz string.

Each task becomes one "source" with a `sourceNNN_` stem prefix, reusing the
existing multi-source mechanism so `source_for_stem` routes the right T5
embedding to each episode. Unlike so101, `encode_instructions()` loads T5 once
and encodes all 15 prompts, instead of reloading the model per source.

The long per-task `prompt_template` strings in the RoboTwin task configs are
*not* used: they are video-generation prompts describing the scene, whereas the
IDM wants a short instruction. Switch to them by setting
`instruction_source: explicit` and pasting them into `instructions`.

### Validation split

Use `val_ratio`, not `val_episode_ranges`. `MimicDataset.normalize_val_episode_ranges`
builds `episode_%06d.zarr` names, which cannot address the
`sourceNNN_<task>_episode_NNNNNN.zarr` stems. `val_ratio` hashes the stem and
so holds out the same episodes for the video finetune and the IDM — keep the
two stages' `val_ratio` identical.

## Registered Configs

Experiments auto-register by iteration, so the names are derived, not written:

* `train_datasets["robotwin"]` in `configs/defaults/data_video.py`
  -> `v2w_robotwin_lora_rank256_lr1.778e-04_bsz32`
* `ACTION_DECODER_NETS["robotwin"]` in `configs/defaults/world2action_pipe.py`
  (`in_channels`/`out_channels` = 14, ~110M params)
  -> `w2a_robotwin_v2w_pretrained_cosmos_lr1.000e-04_layer20_bsz1`

`DATA_CONFIGS` auto-discovers `configs/dataloading/robotwin.yaml`, and
`world2action.py` maps it to the pipe via
`data_config.startswith(pipe)` — hence the dataloading file must stay prefixed
`robotwin`.

## Files

* `scripts/robotwin_pipeline.py`
* `scripts/test_robotwin_pipeline_preprocessing.py`
* `configs/robotwin/{smoke,video_finetune,idm_train}.yaml`
* `model/cosmos_predict2/configs/dataloading/robotwin.yaml`
* `model/cosmos_predict2/configs/dataloading/dataset/robotwin.yaml`
* `model/cosmos_predict2/configs/dataloading/policy_io/robotwin.yaml`
* `model/cosmos_predict2/configs/dataloading/dataset/transform/robotwin_to_robotwin.yaml`
* `model/cosmos_predict2/configs/defaults/data_video.py` (added `"robotwin"`)
* `model/cosmos_predict2/configs/defaults/world2action_pipe.py` (added `"robotwin"`)

## Verification

The converter unit test builds a synthetic 4-episode / 2-task export and checks
zarr keys, dtypes, shapes, timestamp monotonicity and grid spacing, letterbox
padding, per-task instruction routing, short-episode filtering, and the
state/action relationship:

```bash
python scripts/test_robotwin_pipeline_preprocessing.py
```

It needs `numpy`, `zarr`, `PIL` and `av`, i.e. the `model/.venv` environment.

**Not yet verified: Hydra config composition.** `model/.venv` does not exist on
this host and the `mimic-video-cuda126` Apptainer image has no interpreter on
`PATH`, so neither `hydra` nor `zarr` could be imported. Once the venv is
built, run:

```bash
apptainer exec --nv --bind /mnt/personal:/mnt/personal \
  /mnt/personal/korcadav/apptainer/mimic-video-cuda126 bash -c '
    cd /mnt/personal/korcadav/video2vla/mimic-video
    source model/.venv/bin/activate
    python scripts/test_robotwin_pipeline_preprocessing.py &&
    python scripts/robotwin_pipeline.py --config configs/robotwin/smoke.yaml
  '
```

`smoke.yaml` has `dryrun: true` on both stages, so it exercises preprocessing,
T5 encoding and full Hydra composition for both experiments without training.

What *was* verified offline (no zarr/hydra): `py_compile` of all changed Python,
`yaml.safe_load` of all new YAML, and the full converter logic with the zarr/mp4
writers stubbed out — including letterboxing real RoboTwin JPEGs to 480x640
with black padding in rows [0,64) and [416,480), 14-dim action passthrough,
exact 10 Hz uint64 timestamps, stem naming, per-task instruction routing, and
short-episode filtering.
