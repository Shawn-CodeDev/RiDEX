import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

from .collector import FluxCollector
from .config import load_config
from .data import load_rows
from .model import FluxModel
from .progress import Progress
from .records import compact, save_records
from .rewards import SingleRewardClient
from .runtime import (require_compute, initialize_distributed, serialized_load,
                      gather, write_json, barrier)
from .train import reward_metrics


def load_policy(model, checkpoint):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if payload.get('schema') != 'ridex-flux-checkpoint-v1':
        raise ValueError('Expected a release checkpoint; load only trusted checkpoint files.')
    for key in ('model', 'revision', 'lora_rank', 'lora_alpha'):
        if payload['config'][key] != getattr(model.cfg, key):
            raise ValueError(f'Checkpoint differs in {key}.')
    expected = {name: p for name, p in model.pipe.transformer.named_parameters()
                if 'lora_' in name and ('.default.' in name or '.old.' in name)}
    state = payload['model_state']
    if set(expected) != set(state):
        raise ValueError('Adapter names do not match.')
    with torch.no_grad():
        for name, parameter in expected.items():
            if parameter.shape != state[name].shape:
                raise ValueError(f'Adapter shape mismatch: {name}')
            parameter.copy_(state[name].to(parameter))
    return int(payload['completed_epoch'])


def main():
    parser = argparse.ArgumentParser(description='Clean ODE evaluation of the FLUX base or a saved RiDEx/NFT policy.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--endpoints', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--save-images', action='store_true')
    args = parser.parse_args()
    require_compute()
    torch.set_num_threads(1)
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    initialize_distributed()
    cfg = load_config(args.config)
    cfg.validate(world)
    rows = load_rows(Path(cfg.dataset) / 'validation.jsonl', cfg.reward)
    if cfg.eval_prompts > len(rows):
        raise ValueError('Not enough validation prompts.')
    directory = Path(args.output)
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=False)
    barrier()
    progress = Progress(directory, rank, world)
    model = serialized_load(lambda: FluxModel(cfg, torch.device('cuda', local), progress),
                            rank, world, progress)
    epoch = load_policy(model, args.checkpoint) if args.checkpoint else 0
    model.select('default')
    client = SingleRewardClient(args.endpoints, cfg.reward)
    collector = FluxCollector(model, client)
    selected = list(enumerate(rows[:cfg.eval_prompts]))[rank::world]
    records = []
    sigmas = model.schedule(cfg.eval_steps)
    for start in range(0, len(selected), 32):
        chunk = selected[start:start + 32]
        model.prepare([row['prompt'] for _, row in chunk])
        for index, row in chunk:
            record, image = collector.clean(model.latent(cfg.seed + 5_000_000 + index),
                                            sigmas, row, f'eval:{index}')
            record.update(prompt=row['prompt'], prompt_id=row['id'])
            if args.save_images:
                pixels = (image[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype('uint8')
                Image.fromarray(pixels).save(directory / f'{index:05d}.png')
            records.append(compact(record))
            progress.update('evaluation', epoch=epoch, completed=len(records), total=len(selected))
    records = sorted([r for part in gather(records) for r in part], key=lambda r: r['sample_id'])
    if rank == 0:
        metrics = reward_metrics(records, cfg.reward, 'eval')
        metrics.update(epoch=epoch, eval_reward_avg=metrics['eval/reward_display'],
                       eval_reward_hpsv2=metrics['eval/reward_display'])
        write_json(directory / 'metrics.json', metrics)
        save_records(directory / 'samples.jsonl', records)
        write_json(directory / 'config.json', cfg.to_dict())
        print(metrics, flush=True)
    progress.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
