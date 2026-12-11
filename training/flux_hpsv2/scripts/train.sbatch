#!/usr/bin/env bash
#SBATCH --job-name=ridex-flux-hpsv2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=384G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/train-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from training/flux_hpsv2}"
: "${RIDEX_SERVICE_TOKEN:?Export the same token as the reward server}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD"
export CONFIG="${CONFIG:-configs/ridex.json}"
export ENDPOINTS="${ENDPOINTS:-configs/endpoints.json}"
export RUN_DIR="${RUN_DIR:-runs/ridex_flux_hpsv2_${SLURM_JOB_ID}}"
export PYTHON="${PYTHON:-python}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT="${MASTER_PORT:-29500}"
export RESUME="${RESUME:-0}"
srun --kill-on-bad-exit=1 bash -c '
  args=()
  if [[ "$RESUME" == 1 ]]; then args+=(--resume); fi
  exec "$PYTHON" -m torch.distributed.run \
    --nnodes="$SLURM_JOB_NUM_NODES" --nproc_per_node="$GPUS_PER_NODE" \
    --node_rank="$SLURM_NODEID" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
    -m ridex_flux.train --config "$CONFIG" --endpoints "$ENDPOINTS" \
    --run-dir "$RUN_DIR" "${args[@]}"
'
