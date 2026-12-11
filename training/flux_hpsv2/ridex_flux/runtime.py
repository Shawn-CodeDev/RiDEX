from datetime import timedelta
import json
import os
from pathlib import Path
import socket

import torch
import torch.distributed as dist


_control_group = None


def require_compute():
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().startswith(('login', 'head')):
        raise RuntimeError('This workload requires a Slurm compute allocation.')


def initialize_distributed():
    global _control_group
    if int(os.environ.get('WORLD_SIZE', 1)) > 1:
        dist.init_process_group('nccl', timeout=timedelta(hours=2))
        _control_group = dist.new_group(backend='gloo', timeout=timedelta(hours=2))


def control_group():
    if dist.is_initialized() and _control_group is None:
        raise RuntimeError('Initialize the CPU control group before host collectives.')
    return _control_group


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def gather(value):
    if not dist.is_initialized():
        return [value]
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value, group=control_group())
    return values


def barrier():
    if dist.is_initialized():
        dist.barrier(group=control_group())


def serialized_load(factory, rank, world, progress=None):
    result = None
    for loading in range(world):
        if progress:
            progress.update('model_load' if rank == loading else 'model_load_wait',
                            detail=f'loading_rank={loading}')
        error = None
        if rank == loading:
            try:
                result = factory()
            except Exception as exc:
                error = f'rank {rank}: {type(exc).__name__}: {exc}'
        failures = [error for error in gather(error) if error is not None]
        if failures:
            raise RuntimeError('Model initialization failed: ' + '; '.join(failures))
    return result


def select_policy(pipe, name, training=False):
    pipe.transformer.set_adapter(name)
    pipe.transformer.requires_grad_(False)
    pipe.transformer.train(training)
    if training:
        for key, parameter in pipe.transformer.named_parameters():
            if '.default.' in key and 'lora_' in key:
                parameter.requires_grad_(True)


def adapter_items(pipe, name):
    return [(key, p) for key, p in pipe.transformer.named_parameters()
            if f'.{name}.' in key and 'lora_' in key]


def reduce_gradients(parameters):
    world = dist.get_world_size() if dist.is_initialized() else 1
    result = []
    for p in parameters:
        grad = p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(grad)
            grad.div_(world)
        if not torch.isfinite(grad).all():
            raise FloatingPointError('Nonfinite policy gradient.')
        result.append(grad)
        p.grad = None
    return result
