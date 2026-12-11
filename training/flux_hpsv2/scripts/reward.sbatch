#!/usr/bin/env bash
#SBATCH --job-name=ridex-flux-hpsv2-reward
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/reward-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from training/flux_hpsv2}"
: "${RIDEX_SERVICE_TOKEN:?Export an authentication token}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH="$PWD"
printf 'Reward host: %s\n' "$(hostname -f)"
exec "${PYTHON:-python}" -m ridex_flux.reward_server \
  --config "${SCORER_CONFIG:-configs/scorer.json}" \
  --host 0.0.0.0 --port "${REWARD_PORT:-19301}" --device cuda:0
