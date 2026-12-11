"""Single-reward FLUX: standard DiffusionNFT or RiDex with local credit."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .runtime import require_compute
from .data import epoch_plan, exploration_seed, group_advantages, train_seed
from .journal import Journal, load_checkpoint
from .nft import directional_loss, nft_loss, old_policy_decay
from .progress import Progress
from .runtime import (adapter_items, barrier, gather, initialize_distributed,
                                   reduce_gradients, serialized_load, write_json)
from .records import aggregate_counts, compact, save_records, save_state
from .update import step_with_local_credit
from .collector import FluxCollector
from .config import load_config
from .data import load_rows
from .model import FluxModel
from .rewards import SingleRewardClient


def reward_metrics(records, reward, prefix):
    if not records:
        raise ValueError('Empty reward batch.')
    values = np.asarray([r['reward'] for r in records], dtype=np.float64)
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite rewards.')
    display_scale = 100. if reward == 'hpsv2' else 1.
    result = {f'{prefix}/reward_native': float(values.mean()),
              f'{prefix}/reward_std_native': float(values.std()),
              f'{prefix}/reward_display': float(values.mean() * display_scale),
              f'{prefix}/count': len(values)}
    return result


def collect(cfg, model, client, rows, rank, world, epoch, progress):
    plans = epoch_plan(cfg, rows, epoch)[rank::world]
    model.select('old')
    model.prepare([p['row']['prompt'] for p in plans])
    collector = FluxCollector(model, client)
    sigmas = model.schedule()
    samples, centers = [], []
    expected = len(plans) * cfg.images_per_prompt()
    progress.update('collection', epoch=epoch, completed=0, total=expected)
    for plan in plans:
        for slot, seed in enumerate(plan['seeds']):
            key = f'train:{epoch}:{plan["group"]}:{slot}'
            initial = model.latent(seed)
            if cfg.method == 'ridex' and slot < cfg.centers_per_prompt:
                values, center = collector.center(initial, sigmas, plan['row'], key,
                    exploration_seed(cfg, epoch, plan['group'], slot))
                centers.append((plan['row']['prompt'], center, key))
            else:
                value, _ = collector.clean(initial, sigmas, plan['row'], key)
                values = [value]
            for value in values:
                value.update(prompt=plan['row']['prompt'], prompt_id=plan['row']['id'],
                             group=plan['group'], seed_slot=slot, latent_seed=seed)
                samples.append(value)
            progress.update('collection', epoch=epoch, completed=len(samples), total=expected)
    return samples, centers, collector.counts, sigmas


def standard_nft_step(optimizer, parameters, gradients, max_grad_norm):
    """Native AdamW on the globally averaged NFT gradient, with no local step."""
    before = [parameter.detach().cpu().clone() for parameter in parameters]
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient.detach().clone()
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    squared_norm = sum(float((parameter.detach().cpu().double() - old.double()).square().sum())
                       for parameter, old in zip(parameters, before, strict=True))
    return {'grad_norm': float(grad_norm), 'parameter_update_norm': squared_norm ** .5,
            'update/nft_step_norm': squared_norm ** .5, 'update/local_applied_norm': 0.,
            'update/local_applied_ratio': 0., 'update/local_ratio_limit': 0.,
            'update/adam_moments_nft_only': 1.}


def train_update(cfg, model, samples, centers, advantages, sigmas, epoch, world, progress):
    if cfg.method == 'nft' and (centers or any(not sample['clean'] for sample in samples)):
        raise ValueError('Standard NFT may only train on clean independent endpoints.')
    parameters = [p for _, p in adapter_items(model.pipe, 'default')]
    optimizer = model.optimizer
    optimizer.zero_grad(set_to_none=True)
    total = cfg.budget()['images']
    metrics = dict(policy_loss=0., kl_div=0., label_mean=0., local_loss=0.)
    for sample_index, sample in enumerate(samples):
        x0 = sample['latent'].to(model.device)
        conditioning = model.conditioning(sample['prompt'])
        permutation = torch.randperm(cfg.steps, generator=torch.Generator().manual_seed(
            train_seed(cfg, epoch, sample['group'], sample['seed_slot'], 0)))
        # Clean, plus and minus share forward noise and time, but keep their own endpoints.
        for view in range(cfg.steps):
            gen = torch.Generator().manual_seed(train_seed(cfg, epoch, sample['group'], sample['seed_slot'], view))
            noise = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(model.device)
            t = sigmas[permutation[view]].reshape(1)
            xt = (1 - t.view(-1, 1, 1, 1)) * x0 + t.view(-1, 1, 1, 1) * noise
            with torch.no_grad():
                model.select('old')
                old = model.predict(xt, t, conditioning)
                with model.pipe.transformer.disable_adapter():
                    reference = model.predict(xt, t, conditioning)
            model.select('default', training=True)
            prediction = model.predict(xt, t, conditioning)
            advantage = torch.tensor([advantages[sample['sample_id']]], device=model.device)
            loss, fields = nft_loss(x0, xt, t, prediction, old, reference, advantage,
                                   cfg.implicit_beta, cfg.kl_weight)
            (loss.mean() * world / (total * cfg.steps)).backward()
            for key, value in fields.items():
                metrics[key] += float(value) / (total * cfg.steps)
            del loss, prediction, old, reference
        progress.update('optimization', epoch=epoch, completed=sample_index + 1, total=len(samples))
    nft_grad = reduce_gradients(parameters)
    nft_sq = sum(float(g.double().square().sum()) for g in nft_grad)
    local_sq, dot = 0., 0.
    if cfg.method == 'nft':
        update = standard_nft_step(optimizer, parameters, nft_grad, cfg.max_grad_norm)
    else:
        for prompt, center, _ in centers:
            if center.diagnostics['rank_zero']:
                continue
            model.select('default', training=True)
            prediction = model.predict(center.state.to(model.device), center.time.to(model.device),
                                        model.conditioning(prompt))
            loss = directional_loss(prediction, center)
            (loss * world / cfg.budget()['centers']).backward()
            metrics['local_loss'] += float(loss.detach()) / cfg.budget()['centers']
            del loss, prediction
        local_grad = reduce_gradients(parameters)
        local_sq = sum(float(g.double().square().sum()) for g in local_grad)
        dot = sum(float((a.double() * b.double()).sum()) for a, b in zip(nft_grad, local_grad))
        update = step_with_local_credit(optimizer, parameters, nft_grad, local_grad,
                                        cfg.max_grad_norm, cfg.local_update_ratio)
    decay = old_policy_decay(epoch)
    with torch.no_grad():
        for (_, target), (_, value) in zip(adapter_items(model.pipe, 'old'), adapter_items(model.pipe, 'default')):
            target.mul_(decay).add_(value, alpha=1 - decay)
    result = {key: sum(part[key] for part in gather(metrics)) for key in metrics}
    result.update(update, optimizer_step=epoch, old_policy_decay=decay,
                  learning_rate=cfg.learning_rate, nft_grad_norm=nft_sq ** .5,
                  local_grad_norm=local_sq ** .5,
                  local_nft_cosine=dot / max((nft_sq * local_sq) ** .5, 1e-30))
    return result


def exploration_metrics(diagnostics):
    result = {'exploration/centers': len(diagnostics)}
    if diagnostics:
        for key in ('rank', 'credit', 'total_delta', 'even_response', 'odd_response', 'best_branch_lift',
                    'proposal_norm', 'direction_norm', 'scale', 'rank_zero'):
            result[f'exploration/{key}'] = float(np.mean([d[key] for d in diagnostics]))
        result['exploration/nonzero_pair_rate'] = float(np.mean([d['total_delta'] != 0 for d in diagnostics]))
    return result


def evaluate(cfg, model, client, rows, rank, world, epoch, progress):
    model.select('default')
    sigmas = model.schedule(cfg.eval_steps)
    selected = list(enumerate(rows[:cfg.eval_prompts]))[rank::world]
    collector = FluxCollector(model, client)
    records = []
    for start in range(0, len(selected), 32):
        chunk = selected[start:start + 32]
        model.prepare([row['prompt'] for _, row in chunk])
        for index, row in chunk:
            value, _ = collector.clean(model.latent(cfg.seed + 5_000_000 + index), sigmas,
                                        row, f'eval:{index}')
            records.append(compact(value))
            progress.update('evaluation', epoch=epoch, completed=len(records), total=len(selected))
    return sorted([r for part in gather(records) for r in part], key=lambda r: r['sample_id']), collector.counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--endpoints', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Separate one-epoch integration run, never a formal result.')
    args = parser.parse_args(argv)
    require_compute()
    torch.set_num_threads(1)
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    local_world = int(os.environ.get('LOCAL_WORLD_SIZE', 1))
    if torch.cuda.device_count() < local_world or int(os.environ.get('SLURM_CPUS_PER_TASK', 1)) < local_world:
        raise RuntimeError('Allocate one visible GPU and CPU per rank.')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    initialize_distributed()
    cfg = load_config(args.config)
    if args.smoke:
        cfg = replace(cfg, prompts_per_epoch=world, clean_per_prompt=2,
                      centers_per_prompt=1 if cfg.method == 'ridex' else 0,
                      epochs=1, eval_prompts=world, eval_freq=1, save_freq=1, wandb_mode='disabled')
    cfg.validate(world)
    directory = Path(args.run_dir)
    if rank == 0 and not args.resume:
        directory.mkdir(parents=True, exist_ok=False)
    barrier()
    progress = Progress(directory, rank, world)
    progress.update('startup')
    rows = load_rows(Path(cfg.dataset) / 'train.jsonl', cfg.reward)
    validation = load_rows(Path(cfg.dataset) / 'validation.jsonl', cfg.reward)
    if cfg.eval_prompts > len(validation):
        raise ValueError('Evaluation request exceeds the fixed validation set.')
    client = SingleRewardClient(args.endpoints, cfg.reward, ready_timeout=900)
    provenance = dict(reward=cfg.reward, scorer_versions=client.versions,
                      reward_scale='native', display_scale=100 if cfg.reward == 'hpsv2' else 1)
    start = 0
    if args.resume:
        preview = torch.load(directory / 'latest.pt', map_location='cpu', weights_only=False)
        start = int(preview['completed_epoch'])
        del preview
    journal = Journal(directory, dict(cfg.to_dict(), world_size=world), resume=args.resume,
                      max_epoch=start) if rank == 0 else None
    run_id = gather(journal.run_id if journal else None)[0]
    plans = epoch_plan(cfg, rows, start + 1)[rank::world]

    def factory():
        model = FluxModel(cfg, device, progress)
        model.prepare([p['row']['prompt'] for p in plans])
        return model

    model = serialized_load(factory, rank, world, progress)
    progress.update('model_ready')
    if args.resume:
        payload = load_checkpoint(directory / 'latest.pt', model.pipe.transformer, model.optimizer,
            dict(cfg.to_dict(), world_size=world), provenance, run_id)
        if len(payload['rng_states']) != world:
            raise ValueError('Exact resume requires unchanged world size.')
        torch.set_rng_state(payload['rng_states'][rank]['cpu'])
        torch.cuda.set_rng_state(payload['rng_states'][rank]['cuda'])
        if rank == 0:
            journal.log(start, payload['metrics'])
        del payload
    else:
        began = time.monotonic()
        records, counts = evaluate(cfg, model, client, validation, rank, world, 0, progress)
        metrics = reward_metrics(records, cfg.reward, 'eval')
        metrics.update(eval_reward_avg=metrics['eval/reward_display'],
            **{f'eval_reward_{cfg.reward}': metrics['eval/reward_display']},
            eval_seconds=max(gather(time.monotonic() - began)))
        metrics.update(aggregate_counts('eval_cost', gather(counts)))
        save_state(directory, cfg, model.pipe, model.optimizer, 0, provenance, run_id, metrics, world)
        if rank == 0:
            save_records(directory / 'eval' / 'epoch_00000.jsonl', records)
            journal.log(0, metrics)
    for epoch in range(start + 1, cfg.epochs + 1):
        began = time.monotonic()
        client.reset_counts()
        samples, centers, counts, sigmas = collect(cfg, model, client, rows, rank, world, epoch, progress)
        records = sorted([r for part in gather([compact(s) for s in samples]) for r in part],
                         key=lambda r: r['sample_id'])
        if len(records) != cfg.budget()['images'] or len({r['sample_id'] for r in records}) != len(records):
            raise RuntimeError('Global image budget or sample IDs differ.')
        advantages = dict(zip([r['sample_id'] for r in records], group_advantages(
            [r['group'] for r in records], [r['reward'] for r in records])))
        metrics = reward_metrics(records, cfg.reward, 'train/all')
        clean = [r for r in records if r['clean']]
        metrics.update(reward_metrics(clean, cfg.reward, 'train/clean'))
        metrics.update(reward_avg=metrics['train/clean/reward_display'],
            **{f'reward_{cfg.reward}': metrics['train/clean/reward_display']},
            images_generated=len(records), clean_images=len(clean), prompts=cfg.prompts_per_epoch,
            collection_seconds=max(gather(time.monotonic() - began)))
        metrics.update(aggregate_counts('collection_cost', gather(counts)))
        metrics.update(aggregate_counts('train_scorer_cost', gather(client.counts)))
        diagnostics = [r for part in gather([dict(c.diagnostics, sample_id=k) for _, c, k in centers]) for r in part]
        metrics.update(exploration_metrics(diagnostics))
        update_start = time.monotonic()
        metrics.update(train_update(cfg, model, samples, centers, advantages, sigmas, epoch, world, progress))
        metrics['update_seconds'] = max(gather(time.monotonic() - update_start))
        metrics['train_gpu_hours'] = world * (metrics['collection_seconds'] + metrics['update_seconds']) / 3600
        del samples, centers
        if epoch % cfg.eval_freq == 0:
            eval_start = time.monotonic()
            eval_records, eval_counts = evaluate(cfg, model, client, validation, rank, world, epoch, progress)
            metrics.update(reward_metrics(eval_records, cfg.reward, 'eval'))
            metrics.update(eval_reward_avg=metrics['eval/reward_display'],
                **{f'eval_reward_{cfg.reward}': metrics['eval/reward_display']},
                eval_seconds=max(gather(time.monotonic() - eval_start)))
            metrics.update(aggregate_counts('eval_cost', gather(eval_counts)))
            if rank == 0:
                save_records(directory / 'eval' / f'epoch_{epoch:05d}.jsonl', eval_records)
        metrics['epoch_seconds'] = max(gather(time.monotonic() - began))
        metrics['cuda_peak_gib'] = max(gather(torch.cuda.max_memory_allocated(device) / 2**30))
        progress.update('checkpoint', epoch=epoch)
        save_state(directory, cfg, model.pipe, model.optimizer, epoch, provenance, run_id, metrics, world)
        if rank == 0:
            save_records(directory / 'samples' / f'epoch_{epoch:05d}.jsonl', records)
            save_records(directory / 'exploration' / f'epoch_{epoch:05d}.jsonl', diagnostics)
            journal.log(epoch, metrics)
            print(f'epoch={epoch} images={len(records)} reward_{cfg.reward}={metrics["reward_avg"]:.6f}', flush=True)
        barrier()
        progress.update('epoch_complete', epoch=epoch)
    if journal:
        journal.close()
    progress.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
