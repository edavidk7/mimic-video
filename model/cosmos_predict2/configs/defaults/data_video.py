import copy

from hydra.core.config_store import ConfigStore
from megatron.core import parallel_state
from omegaconf import MISSING
from torch.utils.data import DataLoader
from torch.utils.data import Dataset as Dataset_

from cosmos_predict2.data.dataset_video import Dataset, MultiDataset
from cosmos_predict2.data.resumable_sampler import ResumableDistributedSampler
from imaginaire.lazy_config import LazyCall as L


def get_sampler(dataset, shuffle: bool = True, seed: int = 0) -> ResumableDistributedSampler:
    return ResumableDistributedSampler(
        dataset,
        num_replicas=parallel_state.get_data_parallel_world_size(),
        rank=parallel_state.get_data_parallel_rank(),
        shuffle=shuffle,
        seed=seed,
    )


cs = ConfigStore.instance()

train_datasets: dict[str, Dataset_] = {
    "so101": L(Dataset)(
        dataset_dir=...,
        num_frames=25,
        video_size=[480, 640],
        data_fps=10.0,
        effective_fps=10.0,
        is_val=False,
        obs_history=5,
    ),
    # RoboTwin 2.0 (aloha-agilex). Frames are resized to 480x640 by
    # scripts/robotwin_pipeline.py, so video_size matches so101/bridge.
    # num_frames=41 == obs_history(5) + 36 future frames; Dataset derives
    # state_t = 1 + (41-1)//4 = 11, matching policy_io/robotwin.yaml so the
    # video finetune and the IDM see the same temporal window.
    #
    # RoboTwin's true rate is 16.666... Hz, but data_fps/effective_fps are
    # deliberately BOTH 10.0. Two independent things read these:
    #
    #  1. Frame selection: `step = data_fps / effective_fps` (dataset_video.py
    #     _get_frames). Only the RATIO matters, so 10/10 gives step == 1.0 --
    #     every native frame, in order, exactly once. NO RESAMPLING. Setting
    #     both to 50/3 would give the identical step and identical frames.
    #
    #  2. The scalar fps conditioning token: `data["fps"] = int(effective_fps)`,
    #     which is embedded and fed to the DiT. The pretrained Cosmos-Predict2
    #     2B checkpoint is the "480p 10FPS" variant and was trained with this
    #     token equal to 10 (see config_video2world.py `assert fps == 10` on
    #     the pipeline selector). Declaring 50/3 here would make the token
    #     int(16.666...) == 16 -- a value that is neither the pretraining value
    #     nor the true rate, silently truncated, and out of distribution.
    #
    # So: feed the native frames untouched (the user's requirement) while
    # telling the backbone the fps it was pretrained with. This is consistent
    # with the premise that the backbone has no real notion of wall-clock time;
    # the clip simply depicts 1.67x more elapsed time per token than the token
    # claims. If you ever change these, change BOTH so the ratio stays 1.0.
    "robotwin": L(Dataset)(
        dataset_dir=...,
        num_frames=41,
        video_size=[480, 640],
        data_fps=10.0,
        effective_fps=10.0,
        is_val=False,
        obs_history=5,
    ),
    "bridge": L(Dataset)(
        dataset_dir=...,
        num_frames=61,
        video_size=[480, 640],
        is_val=False,
        obs_history=5,
        is_multi_img=True,
    ),
    "libero_spatial_agentview": L(Dataset)(
        dataset_dir=...,
        num_frames=61,
        video_size=[480, 640],
        data_fps=20.0,
        is_val=False,
        include_only_with_substrings=["libero_spatial", "agentview"],
        obs_history=5,
    ),
    "libero_goal_agentview": L(Dataset)(
        dataset_dir=...,
        num_frames=61,
        video_size=[480, 640],
        data_fps=20.0,
        is_val=False,
        include_only_with_substrings=["libero_goal", "agentview"],
        obs_history=5,
    ),
    "libero_object_agentview": L(Dataset)(
        dataset_dir=...,
        num_frames=61,
        video_size=[480, 640],
        data_fps=20.0,
        is_val=False,
        include_only_with_substrings=["libero_object", "agentview"],
        obs_history=5,
    ),
}

val_datasets: dict[str, Dataset_] = {}
for k, v in train_datasets.items():
    ds = copy.deepcopy(v)
    ds.is_val = True  # ty:ignore[unresolved-attribute]
    val_datasets[k] = ds


dataset_mixes = {}

for name, mix in dataset_mixes.items():
    train_datasets[name] = L(MultiDataset)(**{k: train_datasets[k] for k in mix.split(",")})
    val_datasets[name] = L(MultiDataset)(**{k: val_datasets[k] for k in mix.split(",")})

dataloader_video_train = L(DataLoader)(
    dataset="${video_dataset_train}",
    sampler=L(get_sampler)(dataset="${video_dataset_train}"),
    batch_size=MISSING,
    prefetch_factor=8,
    drop_last=True,
    num_workers=12,
    pin_memory=True,
    persistent_workers=True,
    in_order=False,
)
dataloader_video_val = L(DataLoader)(
    dataset="${video_dataset_val}",
    sampler=L(get_sampler)(dataset="${video_dataset_val}", shuffle=False),
    batch_size=1,
    drop_last=False,
    num_workers=0,
    pin_memory=False,
    persistent_workers=False,
    in_order=False,
)


def register_training_and_val_video_data() -> None:
    cs = ConfigStore.instance()

    for name, ds in train_datasets.items():
        cs.store(
            group="video_dataset_train",
            package="video_dataset_train",
            name=name,
            node=ds,
        )

    for name, ds in val_datasets.items():
        cs.store(
            group="video_dataset_val",
            package="video_dataset_val",
            name=name,
            node=ds,
        )

    cs.store(
        group="dataloader_train",
        package="dataloader_train",
        name="vanilla",
        node=dataloader_video_train,
    )
    cs.store(
        group="dataloader_val",
        package="dataloader_val",
        name="vanilla",
        node=dataloader_video_val,
    )
