"""Standard FLUX NFT must never collect probes or apply a local correction."""
from contextlib import contextmanager
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch

from ridex_flux.data import epoch_plan, group_advantages
from ridex_flux.runtime import select_policy
from ridex_flux.config import FluxConfig, load_config
from ridex_flux.train import collect, exploration_metrics, standard_nft_step, train_update


class Adapters(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({key: torch.nn.Linear(1, 1, bias=False)
                                         for key in ('default', 'old')})
        for parameter in self.parameters():
            parameter.data.fill_(.03)
        self.active = 'old'
        self.disabled = False

    def set_adapter(self, name):
        self.active = name

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False


class ToyFlux:
    def __init__(self, cfg):
        self.cfg, self.device = cfg, torch.device('cpu')
        self.pipe = SimpleNamespace(transformer=Adapters())
        self.optimizer = torch.optim.AdamW(self.pipe.transformer.lora_A['default'].parameters(),
                                           lr=cfg.learning_rate)

    def select(self, name, training=False):
        select_policy(self.pipe, name, training)

    def prepare(self, prompts):
        pass

    def conditioning(self, prompt):
        return .05

    def schedule(self):
        return torch.tensor([1., .6, .2, 0.])

    def latent(self, seed):
        return torch.randn((1, 1, 2, 2), generator=torch.Generator().manual_seed(seed))

    def predict(self, state, sigma, conditioning):
        transformer = self.pipe.transformer
        offset = 0. if transformer.disabled else transformer.lora_A[transformer.active].weight.reshape(1, 1, 1, 1)
        return .2 * state + offset + conditioning

    def decode(self, state):
        return state.sigmoid()


class Reward:
    def score(self, images, rows, ids):
        return [dict(sample_id=key, reward=float(image.square().mean()), scores={}, details={})
                for key, image in zip(ids, images)]

    def image_gradient(self, *args):
        pytest.fail('Standard NFT must not request reward gradients.')


def test_baseline_budget_and_matched_settings():
    nft = load_config('configs/diffusionnft.json')
    ridex = load_config('configs/ridex.json')
    assert nft.budget() == dict(images=1152, centers=0, pair_images=0, clean_images=1152)
    assert nft.budget()['images'] == ridex.budget()['images']
    differences = {key for key in nft.to_dict() if nft.to_dict()[key] != ridex.to_dict()[key]}
    assert differences == {'method', 'clean_per_prompt', 'centers_per_prompt', 'local_update_ratio'}
    rows = [dict(id=str(i), prompt=f'prompt {i}') for i in range(64)]
    for world in (1, 4, 8):
        nft.validate(world)
    plans = epoch_plan(nft, rows, 1)
    assert [p['row']['id'] for p in plans] == [p['row']['id'] for p in epoch_plan(ridex, rows, 1)]
    assert all(len(p['seeds']) == len(set(p['seeds'])) == 36 for p in plans)
    for invalid in [replace(nft, centers_per_prompt=1), replace(nft, local_update_ratio=.1),
                    replace(nft, centers_per_prompt=-1)]:
        with pytest.raises(ValueError):
            invalid.validate()
    assert exploration_metrics([]) == {'exploration/centers': 0}
    json.dumps(exploration_metrics([]), allow_nan=False)


def test_native_adamw_exact_equivalence():
    parameters = [torch.nn.Parameter(torch.tensor([.1, -.2])), torch.nn.Parameter(torch.tensor([.3]))]
    expected = [torch.nn.Parameter(p.detach().clone()) for p in parameters]
    actual_opt = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=1e-4)
    expected_opt = torch.optim.AdamW(expected, lr=3e-4, weight_decay=1e-4)
    for step in range(4):
        gradients = [torch.tensor([2. + step, -1.]), torch.tensor([.5])]
        for parameter, gradient in zip(expected, gradients):
            parameter.grad = gradient.clone()
        torch.nn.utils.clip_grad_norm_(expected, 1., error_if_nonfinite=True)
        expected_opt.step()
        expected_opt.zero_grad(set_to_none=True)
        metrics = standard_nft_step(actual_opt, parameters, gradients, 1.)
        assert metrics['update/local_applied_norm'] == 0
        for actual, target in zip(parameters, expected):
            assert torch.equal(actual, target)
            for key, value in actual_opt.state[actual].items():
                assert torch.equal(value, expected_opt.state[target][key])


def test_clean_collection_and_nft_update_without_local_paths(monkeypatch):
    import ridex_flux.train as train
    from ridex_flux.collector import FluxCollector

    def forbidden(*args, **kwargs):
        pytest.fail('A RiDex-only operation was called in standard NFT.')

    monkeypatch.setattr(FluxCollector, 'center', forbidden)
    monkeypatch.setattr(train, 'directional_loss', forbidden)
    monkeypatch.setattr(train, 'step_with_local_credit', forbidden)
    cfg = FluxConfig(reward='hpsv2', dataset='unused', method='nft', prompts_per_epoch=2,
                     clean_per_prompt=4, centers_per_prompt=0, local_update_ratio=0.,
                     steps=3, action_step=1)
    cfg.validate()
    model = ToyFlux(cfg)
    progress = SimpleNamespace(update=lambda *args, **kwargs: None)
    rows = [dict(id=f'p{i}', prompt=f'prompt {i}') for i in range(2)]
    samples, centers, counts, sigmas = collect(cfg, model, Reward(), rows, 0, 1, 1, progress)
    assert len(samples) == 8 and not centers and all(s['clean'] for s in samples)
    assert len({s['sample_id'] for s in samples}) == 8
    assert counts == dict(model_calls=24, cfg_extra_calls=0, decoded_images=8,
                          action_vjps=0, canonical_images=8, terminal_rollouts=8)
    advantages = dict(zip([s['sample_id'] for s in samples], group_advantages(
        [s['group'] for s in samples], [s['reward'] for s in samples])))
    before = model.pipe.transformer.lora_A['default'].weight.detach().clone()
    metrics = train_update(cfg, model, samples, centers, advantages, sigmas, 1, 1, progress)
    current = model.pipe.transformer.lora_A['default'].weight.detach()
    assert not torch.equal(current, before)
    assert int(model.optimizer.state[model.pipe.transformer.lora_A['default'].weight]['step']) == 1
    assert metrics['local_loss'] == metrics['local_grad_norm'] == 0.
    assert metrics['old_policy_decay'] == .001
    torch.testing.assert_close(model.pipe.transformer.lora_A['old'].weight, .001 * before + .999 * current)
    json.dumps(metrics, allow_nan=False)
    samples[0]['clean'] = False
    with pytest.raises(ValueError, match='clean independent'):
        train_update(cfg, model, samples, [], advantages, sigmas, 2, 1, progress)
