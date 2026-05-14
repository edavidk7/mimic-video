#!/usr/bin/env bash
# Launch IDM training inside the mimic-video Apptainer container.
# Run from anywhere: ./commands/train_idm.sh
# Optional: DRYRUN=0 ./commands/train_idm.sh  (to flip dryrun off at runtime)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="/home/korcadav/personal/apptainer/mimic-video-cuda126"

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
        cd '${REPO_ROOT}'
        set -a; source .env; set +a
        source model/.venv/bin/activate

        # Recommended NCCL/TE settings for this training stack
        export CUDA_DEVICE_MAX_CONNECTIONS=1
        export NVTE_FUSED_ATTN=0
        export TOKENIZERS_PARALLELISM=false

        exec python scripts/so101_pipeline.py \
            --config configs/so101-task1-mini-v1-birdview/idm_train.yaml
    "
