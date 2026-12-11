# FLUX.1-dev + HPSv2.1

Standalone RiDEx training and a matched DiffusionNFT baseline on FLUX.1-dev.
This directory does not import the SD3 training package or the MRRL workspace.
The baseline ports the negative-aware NFT objective to FLUX; it is not an
official NVIDIA FLUX trainer.

## Recipe

| Setting | RiDEx | DiffusionNFT |
| :--- | ---: | ---: |
| Prompts / epoch | 32 | 32 |
| Independent clean seeds / prompt | 32 | 36 |
| Exploration centers / prompt | 2 | 0 |
| Perturbed endpoints / center | 2 | 0 |
| Images / epoch | **1152** | **1152** |
| Resolution | 512 | 512 |
| Rollout / eval steps | 10 / 28 | 10 / 28 |
| Guidance embedding | 3.5 | 3.5 |
| Learning rate | 3e-4 | 3e-4 |
| LoRA rank / alpha | 32 / 64 | 32 / 64 |
| NFT implicit beta / reference weight | 1 / 1e-4 | 1 / 1e-4 |
| Eval / numbered checkpoint interval | 10 epochs | 10 epochs |

The global image budget does not change with the number of training GPUs.
Microbatch size is one. Gradients accumulate over all local samples and ten
noising views, then are globally averaged for one optimizer update per epoch.

RiDEx injects at the ninth velocity prediction (zero-based index 8). It
backpropagates the raw HPSv2.1 cosine score through the decoded image and the
complete remaining ODE suffix to propose a rank-one action direction. Two
continuations reuse the same prefix, state and behavior prediction and apply
opposite perturbations of magnitude `0.005 * ||velocity||`. Their signed terminal
reward difference supervises the saved state. All 1152 endpoints also contribute
to the NFT objective. No reward filter or resampling is enabled.

Only NFT gradients enter AdamW moments. The local proposal uses the post-NFT
second moment, removes its conflicting projection on the NFT step, and is
bounded to 10% of that step's norm. This is a geometric constraint, not a
guarantee of reward improvement. FLUX guidance embeddings are not true CFG.

## Environment

Python 3.12 is the reference environment. Create a new environment; do not alter
an existing training environment. Install packages on a compute/build node:

```bash
git clone https://github.com/Shawn-CodeDev/RiDEX.git
cd RiDEX/training/flux_hpsv2
conda create -n ridex-flux python=3.12 -y
conda activate ridex-flux
pip install torch==2.12.0 torchvision==0.27.0
pip install -e .
```

Use a PyTorch CUDA build supported by your cluster driver. The reference
implementation uses bf16 base weights, fp32 LoRA master weights and fp32 solver
states, activation checkpointing and text-encoder CPU offload. Each rank keeps
its own FLUX replica. Provision about 48 GB GPU memory and 48 GB host memory per
training rank; exact peaks depend on the software stack. H200 is supported,
but this release does not claim a newly measured H200 memory/performance result.

## Models And Prompts

Accept the [FLUX.1-dev access and model terms](https://huggingface.co/black-forest-labs/FLUX.1-dev),
then cache the pinned model before running offline jobs:

```bash
hf auth login
hf download black-forest-labs/FLUX.1-dev --revision 45d95c497444bbaebe766e1528792fc9158c0c3a
hf download laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin --local-dir reward_ckpts/openclip
hf download xswu/HPSv2 HPS_v2.1_compressed.pt --local-dir reward_ckpts/hpsv2
```

Set the two absolute checkpoint paths in your copy of
`configs/scorer.example.json`, saved as `configs/scorer.json`.
The scorer remains fp32 and returns raw cosine scores, not scores divided by an
additional reward constant.

Supply the original PickScore/HPS prompt splits as one prompt per line. No
dataset or weights are redistributed. On a scheduler-allocated compute node:

```bash
python scripts/prepare_data.py --train /path/to/pickscore/train.txt --validation /path/to/pickscore/test.txt
```

This creates `data/hpsv2/train.jsonl` and `validation.jsonl`, preserving source
order. Existing normalized JSONL may instead be supplied by changing `dataset`
in the configuration. Each row is `{"id": "unique-id", "prompt": "image description"}`.
The reference splits contain 25,432 training and 2,048 held-out prompts.
Evaluation uses the first 256 held-out prompts and fixed seeds; this is not the
complete HPS benchmark. Never change the held-out order during a run.

## Reward Server

All launchers require Slurm allocations. Partition, account, QOS and node names
are deliberately not hardcoded. Use your site's options with `sbatch`.
An additional single GPU hosts the authenticated scorer.

```bash
mkdir -p logs
export RIDEX_SERVICE_TOKEN="$(openssl rand -hex 32)"
sbatch scripts/reward.sbatch
```

Keep the token private and export the same value to the training job. The server
prints its hostname. Put that address and port in `configs/endpoints.json`,
following `configs/endpoints.example.json`, then wait for readiness:

```bash
curl --fail http://reward-node:19301/health
```

The health response must report HPSv2 with gradient support. Training waits up
to 900 seconds for a scorer; it does not launch or allocate one implicitly.
Use a trusted cluster network or encrypted tunnel; do not expose this HTTP
service or its bearer token to the public internet. Scoring microbatches are at
most four images, gradient requests one image. No pickle payload is accepted.

## Training

```bash
export WANDB_API_KEY="your-key"
export WANDB_ENTITY="your-team"
sbatch scripts/train.sbatch
```

Defaults: one node, eight GPUs, 500 epochs, online W&B in project
`ridex-flux1dev`. To use the baseline:

```bash
CONFIG=configs/diffusionnft.json sbatch --job-name=nft-flux-hpsv2 scripts/train.sbatch
```

For 16 GPUs across two eight-GPU nodes:

```bash
sbatch --nodes=2 scripts/train.sbatch
```

For four GPUs:

```bash
GPUS_PER_NODE=4 sbatch --gpus-per-node=4 --cpus-per-task=4 --mem=192G scripts/train.sbatch
```

All nodes need the same code, model cache, run directory and reward endpoint.
Use a different `MASTER_PORT` for overlapping jobs on the same nodes.
The scorer must remain allocated for the entire training job; extend/restart it
using your scheduler when needed.

## Logging And Resume

- `epoch` is the explicit W&B x axis. Epoch 0 is actual base-model evaluation.
- `reward_hpsv2` and `reward_avg` are clean ODE scores multiplied by 100.
- `eval_reward_hpsv2` and `eval_reward_avg` use the same display scale.
- `train/clean/reward_native`, `train/all/reward_native` and
  `eval/reward_native` retain raw cosine units.
- Local credit, pair response, gradient alignment, actual step norms, scorer
  queries, generation time, update time and memory are logged separately.
- `latest.pt` is atomically saved after every completed epoch; numbered
  checkpoints are retained every ten epochs.
- `epochs.json`, `outbox.json` and `run.json` preserve metrics and W&B identity.

```bash
RESUME=1 RUN_DIR=runs/ridex_flux_hpsv2_JOBID sbatch scripts/train.sbatch
```

Resume with the same global world size, scientific settings, scorer version,
dataset and W&B entity/project. The epoch limit may be increased. Do not mix run
directories, remove their journal files, or resume an older checkpoint over newer
logged history. Only load trusted checkpoints: training states contain PyTorch
optimizer data. The fresh release schema does not import historical MRRL runs.

## Evaluation And Images

Inline evaluation uses the current policy without exploration. For independent
evaluation, inside an allocation with enough visible GPUs:

```bash
torchrun --standalone --nproc_per_node=8 -m ridex_flux.evaluate \
  --config configs/ridex.json --endpoints configs/endpoints.json \
  --checkpoint runs/RUN/checkpoints/epoch_00100.pt \
  --output runs/eval_00100 --save-images
```

Omit `--checkpoint` for base-model evaluation with identical prompts and seeds.
The output contains images (optional), per-prompt JSONL and aggregate metrics.
Independent evaluation does not overwrite training W&B history; inline
evaluation is logged automatically.

## Tests And Files

On a compute node, run `pip install -r requirements-dev.txt`, then
`python -m pytest -q`. Tests use toy models and local HTTP fixtures, not real
weights or cloud credentials. For an optional real one-epoch integration test,
use a separate run directory and pass `--smoke` to `ridex_flux.train`; it disables
W&B and reduces the prompt budget. Never label smoke output as a formal result.

| File | Responsibility |
| :--- | :--- |
| `ridex_flux/train.py` | Collection, NFT/local updates, inline eval and resume |
| `ridex_flux/collector.py` | Shared-prefix terminal gradient and antithetic probes |
| `ridex_flux/model.py` | FLUX packing, shifted Euler schedule, LoRA and decoding |
| `ridex_flux/scorer.py`, `reward_server.py` | HPSv2.1 scoring and image gradients |
| `ridex_flux/nft.py`, `update.py` | Negative-aware loss and bounded local update |
| `ridex_flux/journal.py` | Atomic checkpoints and durable epoch logging |
| `ridex_flux/evaluate.py` | Independent clean evaluation and image export |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for code attribution and model
license boundaries. The repository's MIT license does not relicense model
weights, datasets or third-party code.
