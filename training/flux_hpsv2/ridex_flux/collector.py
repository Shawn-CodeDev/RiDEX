"""Reusable-prefix terminal probes, followed by credit at the perturbed state."""
import math
from dataclasses import dataclass

import torch

from .model import euler_step


@dataclass
class Center:
    state: torch.Tensor
    velocity: torch.Tensor
    direction: torch.Tensor
    scale: torch.Tensor
    time: torch.Tensor
    credit: float
    diagnostics: dict


class FluxCollector:
    def __init__(self, model, client):
        self.model, self.client, self.cfg = model, client, model.cfg
        self.counts = dict(model_calls=0, cfg_extra_calls=0, decoded_images=0,
                           action_vjps=0, canonical_images=0, terminal_rollouts=0)

    def predict(self, state, sigma, conditioning):
        self.counts['model_calls'] += len(state)
        return self.model.predict(state, sigma, conditioning)

    def decode(self, state):
        self.counts['decoded_images'] += len(state)
        return self.model.decode(state)

    def score(self, images, row, ids):
        self.counts['canonical_images'] += len(ids)
        return self.client.score(images.detach(), [row] * len(ids), ids)

    def suffix(self, state, velocity, sigmas, conditioning, action):
        index = self.cfg.action_step
        state = euler_step(state, velocity + action, sigmas[index], sigmas[index + 1])
        for i in range(index + 1, len(sigmas) - 1):
            state = euler_step(state, self.predict(state, sigmas[i], conditioning), sigmas[i], sigmas[i + 1])
        self.counts['terminal_rollouts'] += 1
        return state

    @torch.no_grad()
    def clean(self, initial, sigmas, row, sample_id):
        conditioning = self.model.conditioning(row['prompt'])
        state = initial
        for i in range(len(sigmas) - 1):
            state = euler_step(state, self.predict(state, sigmas[i], conditioning), sigmas[i], sigmas[i + 1])
        self.counts['terminal_rollouts'] += 1
        image = self.decode(state)
        record = self.score(image, row, [sample_id])[0]
        record.update(latent=state.cpu(), clean=True)
        return record, image.detach().cpu()

    def center(self, initial, sigmas, row, sample_id, exploration_seed):
        if any(p.requires_grad for p in self.model.pipe.transformer.parameters()):
            raise RuntimeError('Freeze behavior parameters for collection.')
        conditioning = self.model.conditioning(row['prompt'])
        index = self.cfg.action_step
        # Both endpoints literally reuse this state and prediction, with no rerun of the prefix.
        with torch.no_grad():
            state = initial
            for i in range(index):
                state = euler_step(state, self.predict(state, sigmas[i], conditioning), sigmas[i], sigmas[i + 1])
            velocity = self.predict(state, sigmas[index], conditioning)
            scale = velocity.float().norm().detach()
        self.model.pipe.transformer.train()
        try:
            with torch.enable_grad():
                action = torch.zeros_like(state, requires_grad=True)
                clean_latent = self.suffix(state, velocity, sigmas, conditioning, scale * action)
                image = self.decode(clean_latent)
                image_gradient, continuous_score = self.client.image_gradient(image.detach(), row, sample_id)
                axis, = torch.autograd.grad(image, action, grad_outputs=image_gradient.to(image))
                axis = axis.detach()
                self.counts['action_vjps'] += 1
            clean_latent, image = clean_latent.detach(), image.detach()
        finally:
            self.model.pipe.transformer.eval()
        norm = axis.float().norm()
        if not torch.isfinite(axis).all() or not torch.isfinite(scale):
            raise FloatingPointError('Nonfinite FLUX proposal.')
        zero_rank = float(norm) <= 1e-12 or float(scale) <= 1e-12
        direction = torch.zeros_like(axis) if zero_rank else axis / norm
        # Isotropic sampling in this reward-proposed rank-one span has only a random sign.
        sign = 1 if torch.randn((), generator=torch.Generator().manual_seed(exploration_seed)) >= 0 else -1
        direction = direction * sign
        records = self.score(image, row, [sample_id])
        records[0].update(latent=clean_latent.cpu(), clean=True)
        branch_latents, images = [], []
        with torch.no_grad():
            for polarity in (1., -1.):
                endpoint = self.suffix(state, velocity, sigmas, conditioning,
                                       polarity * self.cfg.action_radius * scale * direction)
                branch_latents.append(endpoint.cpu())
                images.append(self.decode(endpoint))
        branches = self.score(torch.cat(images), row, [sample_id + ':plus', sample_id + ':minus'])
        for record, latent in zip(branches, branch_latents):
            record.update(latent=latent, clean=False)
        records.extend(branches)
        base, plus, minus = [r['reward'] for r in records]
        delta = plus - minus
        credit = delta / (2 * self.cfg.action_radius)
        if not math.isfinite(credit):
            raise FloatingPointError('Nonfinite terminal credit.')
        diagnostics = dict(rank=0 if zero_rank else 1, rank_zero=zero_rank,
            proposal='terminal_gradient',
            proposal_norm=float(norm), scale=float(scale), direction_norm=float(direction.norm()),
            radius=self.cfg.action_radius, action_sigma=float(sigmas[index]), action_step=index,
            total_delta=delta, credit=credit, odd_response=delta / 2,
            even_response=(plus + minus) / 2 - base, best_branch_lift=max(plus, minus) - base,
            baseline_reward=base, plus_reward=plus, minus_reward=minus,
            continuous_score=continuous_score, same_state=True)
        center = Center(state.detach().cpu(), velocity.detach().cpu(), direction.detach().cpu(),
                        scale.cpu(), sigmas[index].cpu(), credit, diagnostics)
        return records, center
