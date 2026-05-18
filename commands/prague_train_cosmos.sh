#!/usr/bin/env bash
# Launch Cosmos backbone LoRA training inside the mimic-video Apptainer container.
# Run from anywhere: ./commands/prague_train_cosmos.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="/home/korcadav/personal/apptainer/mimic-video-cuda126"
CONFIG="${CONFIG:-configs/so101-task1-mini-v1-birdview/video_finetune_subsampled_dual_task.yaml}"
IMAGINAIRE_OUTPUT_ROOT="${IMAGINAIRE_OUTPUT_ROOT:-/mnt/personal/korcadav/mimic-video-outputs/cosmos-lora}"

if [[ ! -d "${CONTAINER}" ]]; then
    echo "ERROR: Apptainer sandbox not found at ${CONTAINER}" >&2
    exit 1
fi

exec apptainer exec \
    --nv \
    --writable-tmpfs \
    --bind /mnt/personal:/mnt/personal \
    "${CONTAINER}" \
    bash -c "
        set -euo pipefail
        export REPO_ROOT='${REPO_ROOT}'
        export IMAGINAIRE_OUTPUT_ROOT='${IMAGINAIRE_OUTPUT_ROOT}'
        cd '${REPO_ROOT}'
        set -a; source .env; set +a
        source model/.venv/bin/activate

        # Recommended NCCL/TE settings for this training stack
        export CUDA_DEVICE_MAX_CONNECTIONS=1
        export NVTE_FUSED_ATTN=0
        export TOKENIZERS_PARALLELISM=false
        export OMP_NUM_THREADS=8

        exec python scripts/so101_pipeline.py \
            --config '${CONFIG}'
    "
