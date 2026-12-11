"""Native NFT AdamW plus a bounded, conflict-projected local parameter step."""
import math

import torch


def _dot(left, right):
    return sum(float((a * b).sum()) for a, b in zip(left, right))


@torch.no_grad()
def step_with_local_credit(optimizer, parameters, nft_grad, local_grad,
                           max_grad_norm, local_update_ratio):
    """Keep Adam moments NFT-only; bound the extra step in parameter space.

    The bound is geometric, not a guarantee of increasing held-out reward.
    CPU float64 vectors avoid extra full-size GPU optimizer buffers.
    """
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError('The local-step construction requires AdamW.')
    if not math.isfinite(local_update_ratio) or not 0 <= local_update_ratio <= 1:
        raise ValueError('local_update_ratio must lie in [0, 1].')
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError('max_grad_norm must be finite and positive.')
    groups = {id(p): group for group in optimizer.param_groups for p in group['params']}
    if (not parameters or len(parameters) != len(nft_grad) or len(parameters) != len(local_grad)
            or len({id(p) for p in parameters}) != len(parameters)
            or set(groups) != {id(p) for p in parameters}):
        raise ValueError('Optimizer parameters and gradient lists must match exactly.')
    if any(group.get('maximize', False) or group.get('differentiable', False)
           for group in optimizer.param_groups):
        raise ValueError('Only non-differentiable minimizing AdamW is supported.')
    for p, gn, gf in zip(parameters, nft_grad, local_grad):
        if p.dtype not in (torch.float32, torch.float64):
            raise ValueError('Trainable master parameters must be float32 or float64.')
        if gn.shape != p.shape or gf.shape != p.shape or gn.device != p.device or gf.device != p.device:
            raise ValueError('Gradient shape/device differs from its parameter.')
        if not all(bool(torch.isfinite(v).all()) for v in (p, gn, gf)):
            raise FloatingPointError('Nonfinite parameter or gradient before optimizer step.')

    before = [p.detach().cpu().clone() for p in parameters]
    for p, gn in zip(parameters, nft_grad):
        p.grad = gn.detach().clone()
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    nft_steps = [p.detach().cpu().double() - b.double() for p, b in zip(parameters, before)]
    nft_norm2 = _dot(nft_steps, nft_steps)
    if not math.isfinite(nft_norm2):
        raise FloatingPointError('Nonfinite NFT optimizer step.')

    proposals = []
    for p, gf in zip(parameters, local_grad):
        if local_update_ratio == 0 or nft_norm2 == 0:
            proposals.append(torch.zeros_like(gf, device='cpu', dtype=torch.float64))
            continue
        group, state = groups[id(p)], optimizer.state[p]
        second = state['max_exp_avg_sq' if group['amsgrad'] else 'exp_avg_sq']
        correction = 1 - group['betas'][1] ** float(state['step'])
        denominator = (second.detach().cpu().double() / correction).sqrt().add_(group['eps'])
        proposals.append(-float(group['lr']) * gf.detach().cpu().double() / denominator)
    proposed_norm2 = _dot(proposals, proposals)
    raw_dot = _dot(proposals, nft_steps)
    if not math.isfinite(proposed_norm2) or not math.isfinite(raw_dot):
        raise FloatingPointError('Nonfinite preconditioned local proposal.')
    projection = min(raw_dot / nft_norm2, 0.) if nft_norm2 else 0.
    projected = [f - projection * n for f, n in zip(proposals, nft_steps)]
    projected_norm = math.sqrt(_dot(projected, projected))
    budget = local_update_ratio * math.sqrt(nft_norm2)
    scale = min(1., budget / projected_norm) if projected_norm else 0.
    for p, step in zip(parameters, projected):
        p.add_((step * scale).to(device=p.device, dtype=p.dtype))

    # Measure the applied change, including float32 rounding, not only the proposal.
    total_steps = [p.detach().cpu().double() - b.double() for p, b in zip(parameters, before)]
    applied = [total - nft for total, nft in zip(total_steps, nft_steps)]
    applied_norm2, total_norm2 = _dot(applied, applied), _dot(total_steps, total_steps)
    applied_dot = _dot(applied, nft_steps)
    total_dot = _dot(total_steps, nft_steps)
    if not all(math.isfinite(v) for v in (applied_norm2, total_norm2, applied_dot, total_dot)):
        raise FloatingPointError('Nonfinite corrected policy parameters.')
    return {
        'grad_norm': float(grad_norm),
        'parameter_update_norm': math.sqrt(total_norm2),
        'update/nft_step_norm': math.sqrt(nft_norm2),
        'update/local_proposed_norm': math.sqrt(proposed_norm2),
        'update/local_projected_norm': projected_norm,
        'update/local_applied_norm': math.sqrt(applied_norm2),
        'update/local_applied_ratio': math.sqrt(applied_norm2 / nft_norm2) if nft_norm2 else 0.,
        'update/local_scale': scale,
        'update/local_conflict_removed_norm': -projection * math.sqrt(nft_norm2),
        'update/local_conflict': float(raw_dot < 0),
        'update/local_nft_step_cosine': raw_dot / max(math.sqrt(proposed_norm2 * nft_norm2), 1e-30),
        'update/applied_local_nft_cosine': applied_dot / max(math.sqrt(applied_norm2 * nft_norm2), 1e-30),
        'update/total_nft_cosine': total_dot / max(math.sqrt(total_norm2 * nft_norm2), 1e-30),
        'update/nft_projection_ratio': total_dot / nft_norm2 if nft_norm2 else 0.,
        'update/local_ratio_limit': local_update_ratio,
        'update/adam_moments_nft_only': 1.,
    }
