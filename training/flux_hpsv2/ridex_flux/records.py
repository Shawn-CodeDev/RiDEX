import json
from pathlib import Path
import torch
import torch.distributed as dist
from .journal import save_checkpoint
from .runtime import gather


def compact(sample):
    return {key: value for key, value in sample.items() if key != 'latent'}


def save_records(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as handle:
        for row in records:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    temporary.replace(path)


def aggregate_counts(prefix, values):
    return {f'{prefix}/{key}': sum(row[key] for row in values) for key in values[0]}


def save_state(directory, cfg, pipe, optimizer, epoch, calibration, run_id, metrics, world):
    rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}
    states = gather(rng)
    if not dist.is_initialized() or dist.get_rank() == 0:
        config = dict(cfg.to_dict(), world_size=world)
        save_checkpoint(Path(directory) / 'latest.pt', pipe.transformer, optimizer, epoch,
                        config, calibration, run_id, states, metrics)
        if epoch % cfg.save_freq == 0:
            save_checkpoint(Path(directory) / 'checkpoints' / f'epoch_{epoch:05d}.pt',
                            pipe.transformer, optimizer, epoch, config, calibration,
                            run_id, states, metrics)
