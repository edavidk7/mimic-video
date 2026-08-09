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
  total), i.e. 4.62 s / 12.45 s / 65.1 s at the native 60 ms period. *This
  corrects an earlier estimate of 133/144/203 — the real spread is much wider
  and the horizon choices below account for it.*
* **Rate: 16.666... Hz (60 ms period)**, not the 10 Hz claimed by
  `benchmarks/robotwin/configs/robotwin.yaml`.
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

### Resolution: plain resize

Source is 640x352 (WxH); the Cosmos path takes 480x640 (HxW).
`preprocessing.image.mode` defaults to **`resize`**: a direct resize to
480x640, done **once**, here in preprocessing.

Because the zarr then already holds exactly 480x640,
`CosmosProcessImage`'s `transforms.Resize((480, 640))` is a **no-op** — the
image is resized once, not twice.

Alternatives, available for ablations only:

| `mode` | Effect |
| --- | --- |
| `resize` | **Default.** 640x352 -> 480x640 directly. |
| `letterbox` | Aspect-preserving scale + 64 black rows top and bottom. |
| `crop` | Centre-crop to 4:3 (discards ~26% of the horizontal FOV), then resize. |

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

### Rate and timestamps: 16.666... Hz, never resampled

RoboTwin runs at **16.666... Hz — a frame period of exactly 60 ms** — for both
the camera and the joint command stream (one action per frame).

> `benchmarks/robotwin/configs/robotwin.yaml` declares `action_hz: 10.0` and
> `image_fps: 10.0`. **That file is stale and wrong.** It does say 10.0; do not
> trust it for the data rate.

**Nothing is resampled anywhere.** Native frames pass through one-for-one: no
interpolation, no dropping, no duplication, at any stage.

#### The period is the primitive, not an fps

`preprocessing.frame_period_ns` (60_000_000) is an **exact integer**, and
`timestamp[i] = i * 60_000_000` is exact uint64 arithmetic with zero drift.
The old `preprocessing.fps` key is rejected with an explanatory error.

This matters concretely. The original guarantee was "the rate must divide 1e9
evenly", but evaluated in floating point at this rate it **fails**:

```
1e9 / float(50/3) == 59999999.99999999    # not integral
Fraction(10**9) == Fraction(50,3) * 60_000_000   # exact
```

So the integer period is the drift-free expression of the same guarantee.

#### Why no interpolation can occur

`chunk_reader._read_chunk` always routes lowdim through `interpolate_lowdim`
(`JOINT_POS` is in `ObsType.INTERPOLABLE` and `LieRepr.ABSOLUTE` is in
`INDEPENDENTLY_INTERPOLABLE`) and RGB through `get_closest_indices` (RGB is
*not* interpolable, so pixels are never blended). Those code paths are always
taken — they cannot be switched off. They are exact identities **iff** the
requested timestamps land on the stored grid.

The reader computes:

```python
pred_duration_ns = ceil((horizon - 1) / target_frequency * 1e9)
requested = np.linspace(chunk_start, chunk_start + pred_duration_ns, horizon)
```

`policy_io/robotwin.yaml` sets `target_frequency: 16.666666666666668`, the
exact IEEE double nearest 50/3. With that literal the span comes out to
**exactly** `(horizon - 1) * 60_000_000` ns for every horizon in use:

| Stream | horizon | computed span | exact span | error |
| --- | --- | --- | --- | --- |
| `obs.workspace_rgb` | 5 | 240000000 | 240000000 | **0 ns** |
| `action.joint_action_lowdim` | 30 | 1740000000 | 1740000000 | **0 ns** |
| `action.workspace_rgb` | 36 | 2100000000 | 2100000000 | **0 ns** |

So every requested timestamp is bit-identical to a stored sample:
`interpolate_lowdim` returns the stored values unchanged, and
`get_closest_indices` selects each consecutive native frame exactly once.
`shift_right_by: 0.06` (one native frame) is likewise exact —
`0.06 * 1e9 == 60000000.0` in float64.

**Do not round `target_frequency`.** A truncated `16.6667` yields a span of
2099995801 ns for horizon 36 — ~4.2 us of error — which *would* make the
interpolation non-identity. `test_chunk_reader_grid_alignment()` pins the
literal and includes this as a negative control.

Video and lowdim share one timestamp grid (unlike so101, where lowdim stays at
30 Hz while video is subsampled to 10 Hz).

#### The fps conditioning token stays at 10

`train_datasets["robotwin"]` sets `data_fps=10.0, effective_fps=10.0` — **not**
the true 50/3. This is deliberate, and it does not resample anything. Two
separate things read these values in `dataset_video.Dataset`:

1. **Frame selection:** `step = data_fps / effective_fps`. Only the *ratio*
   matters, so `10/10` gives `step == 1.0` — every native frame, in order,
   exactly once. Setting both to `50/3` would produce the identical `step` and
   the identical frames.
2. **The scalar fps conditioning token:** `data["fps"] = int(effective_fps)`,
   embedded and fed to the DiT. The pretrained Cosmos-Predict2 2B checkpoint is
   the *480p / 10FPS* variant (`config_video2world.py` has `assert fps == 10`
   on the pipeline selector) and was trained with this token equal to 10.

Declaring `50/3` here would make the token `int(16.666...) == 16` — silently
truncated, neither the pretraining value nor the true rate, and out of
distribution. Since the backbone has no real notion of wall-clock time, the
right move is to feed the native frames untouched while telling it the fps it
was pretrained with; the clip simply depicts 1.67x more elapsed time per token
than the token claims. **If you change these, change both so the ratio stays
1.0.**

### Horizons

`policy_io/robotwin.yaml`:

**Frame counts are the fixed quantity; durations are derived.** The binding
constraint is the Cosmos VAE temporal compression,
`(state_t - 1) * 4 + 1 == obs_video + action_video`, which is a pure
frame-count relation, and the backbone does not model wall-clock time. So the
frame counts chosen at the (incorrect) 10 Hz assumption are kept as-is and only
the durations are restated at the true 60 ms period.

| Stream | Horizon (frames) | Duration @ 60 ms |
| --- | --- | --- |
| `obs.workspace_rgb` | 5 | 4 x 60 ms = **0.24 s** history |
| `action.workspace_rgb` | 36 | 35 x 60 ms = **2.10 s** (+0.06 s shift -> t+0.06 .. t+2.16) |
| `obs.joint_state_lowdim` | 1 | - |
| `action.joint_action_lowdim` | 30 | 29 x 60 ms = **1.74 s** lookahead |

`5 + 36 = 41` and `(state_t - 1) * 4 + 1 == 41` gives **`state_t = 11`**, set as
`model.video_pipe_state_t` in the IDM config and `video_model.state_t` in the
video config; `train_datasets["robotwin"].num_frames` is 41 to match.

**Invariant preserved in frames:** the action chunk ends 29 frames (1.74 s)
ahead, strictly inside the video window that ends 36 frames (2.16 s) ahead, so
every predicted action is covered by video context the decoder can actually
cross-attend to.

Episode durations at the true rate: min 77 frames = 4.62 s, mean 207.5 =
12.45 s, max 1085 = 65.1 s. The 41-frame (2.46 s) window fits everywhere.
Episodes shorter than `min_episode_frames` (default 41) are dropped — with the
real length distribution that currently drops nothing, but it guards against a
future export with short episodes.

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
zarr keys, dtypes, shapes, timestamp monotonicity and exact 60 ms grid
spacing, the chunk_reader grid-alignment proof (0 ns error, with a rounded-rate
negative control), resize output, per-task instruction routing, short-episode
filtering, and the state/action relationship:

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
writers stubbed out — including resizing real RoboTwin JPEGs to 480x640,
14-dim action passthrough, exact 60 ms uint64 timestamps, 0 ns chunk_reader
grid alignment for all three multi-step horizons, stem naming, per-task
instruction routing, and short-episode filtering.
