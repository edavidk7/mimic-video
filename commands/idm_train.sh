cd "${REPO_ROOT}"
source .env

pwd

source model/.venv/bin/activate

python scripts/so101_pipeline.py --config configs/so101/idm_train.yaml