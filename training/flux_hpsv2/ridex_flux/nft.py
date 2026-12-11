"""Negative-aware objective from the inspected DiffusionNFT/RiDex reference.

Retains fixed sample denominator,
detached double-precision regression weights and the frozen-base penalty.
"""
import torch


def nft_loss(x0, xt, t, prediction, old_prediction, reference_prediction, advantage,
             beta=1.0, kl_weight=1e-4):
    dims = tuple(range(1, x0.ndim))
    t = t.view(-1, *([1] * (x0.ndim - 1)))
    label = 0.5 + 0.5 * advantage.clamp(-5, 5) / 5
    positive = beta * prediction + (1 - beta) * old_prediction.detach()
    negative = (1 + beta) * old_prediction.detach() - beta * prediction
    xp, xn = xt - t * positive, xt - t * negative
    with torch.no_grad():
        wp = (xp.double() - x0.double()).abs().mean(dims, keepdim=True).clamp_min(1e-5)
        wn = (xn.double() - x0.double()).abs().mean(dims, keepdim=True).clamp_min(1e-5)
    lp, ln = ((xp - x0).square() / wp).mean(dims), ((xn - x0).square() / wn).mean(dims)
    policy = (label * lp + (1 - label) * ln) * 5 / beta
    kl = (prediction - reference_prediction.detach()).square().mean(dims)
    return policy + kl_weight * kl, {'policy_loss': policy.detach().mean(),
                                   'kl_div': kl.detach().mean(), 'label_mean': label.detach().mean()}


def directional_loss(prediction, center):
    scale = center.scale.to(prediction.device).detach()
    if not torch.isfinite(scale).all() or scale <= 0:
        raise ValueError('Invalid saved velocity scale.')
    action = (prediction - center.velocity.to(prediction.device).detach()) / scale
    return -float(center.credit) * (action * center.direction.to(prediction.device).detach()).sum()


def old_policy_decay(completed):
    return min(completed * 0.001, 0.5)
