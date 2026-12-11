from types import SimpleNamespace

import pytest
import torch

from ridex_flux.config import FluxConfig
from ridex_flux.collector import FluxCollector
from ridex_flux.model import FluxModel, euler_step, shifted_schedule


class ToyModel:
    def __init__(self, reward):
        self.cfg = FluxConfig(reward=reward, dataset='unused', steps=4, action_step=1,
                              action_radius=.02, clean_per_prompt=2, centers_per_prompt=1)
        self.pipe = SimpleNamespace(transformer=torch.nn.Linear(1, 1).requires_grad_(False))

    def conditioning(self, prompt):
        return 1. if prompt else .25

    def predict(self, state, sigma, conditioning):
        return .2 * state + conditioning * (1 + sigma)

    def decode(self, latent):
        return latent.sigmoid()


class ToyReward:
    def __init__(self, name):
        self.name = name

    def score(self, images, rows, ids):
        return [dict(sample_id=key, reward=float(image.square().mean()),
                     scores={self.name: float(image.square().mean())}, details={self.name: {}})
                for image, key in zip(images, ids)]

    def image_gradient(self, image, row, key):
        return 2 * image / image.numel(), float(image.square().mean())


@pytest.mark.parametrize('reward', ['hpsv2'])
def test_collector_prefix_reuse_terminal_credit_and_budget(reward):
    model = ToyModel(reward)
    client = ToyReward(reward)
    collector = FluxCollector(model, client)
    initial = torch.linspace(-1, 1, 16).reshape(1, 1, 4, 4)
    sigmas = torch.tensor([1., .8, .5, .3, 0.])
    row = dict(prompt='test')
    records, center = collector.center(initial, sigmas, row, 'center', 44)
    clean, _ = FluxCollector(model, client).clean(initial, sigmas, row, 'clean')
    assert torch.equal(clean['latent'], records[0]['latent'])
    assert [r['clean'] for r in records] == [True, False, False]
    assert center.credit == pytest.approx((records[1]['reward'] - records[2]['reward']) / .04)
    assert center.diagnostics['same_state']
    assert center.direction.norm().item() == pytest.approx(1.)
    assert collector.counts['canonical_images'] == 3
    assert collector.counts['terminal_rollouts'] == 3
    assert collector.counts['model_calls'] == 8 + (reward == 'geneval')
    assert not any(p.requires_grad for p in model.pipe.transformer.parameters())
    if reward == 'hpsv2':
        # First-order terminal slope and measured pair slope must have the same sign.
        assert center.credit * float(center.direction.mean()) < 0
        assert collector.counts['action_vjps'] == 1
    else:
        assert collector.counts['action_vjps'] == 0


def test_full_suffix_gradient_matches_finite_difference():
    model = ToyModel('hpsv2')
    collector = FluxCollector(model, ToyReward('hpsv2'))
    state = torch.linspace(-.4, .4, 16).reshape(1, 1, 4, 4).double()
    sigmas = torch.tensor([1., .8, .5, .3, 0.])
    velocity = model.predict(state, sigmas[1], 1.)
    action = torch.zeros_like(state, requires_grad=True)
    image = model.decode(collector.suffix(state, velocity, sigmas, 1., action))
    grad, = torch.autograd.grad(image.square().mean(), action)
    direction = grad / grad.norm()
    eps = 1e-3
    plus = model.decode(collector.suffix(state, velocity, sigmas, 1., eps * direction)).square().mean()
    minus = model.decode(collector.suffix(state, velocity, sigmas, 1., -eps * direction)).square().mean()
    assert float((plus - minus) / (2 * eps)) == pytest.approx(float(grad.norm()), rel=2e-3)


def test_flux_packing_schedule_and_fractional_timestep():
    from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler
    cfg = FluxConfig(reward='hpsv2', dataset='unused', resolution=32)
    captured = {}

    class FakeTransformer:
        def __call__(self, **kwargs):
            captured.update(kwargs)
            return (kwargs['hidden_states'],)

    model = FluxModel.__new__(FluxModel)
    model.cfg = cfg
    model.pipe = SimpleNamespace(transformer=FakeTransformer(), vae_scale_factor=8,
        _pack_latents=FluxPipeline._pack_latents, _unpack_latents=FluxPipeline._unpack_latents,
        _prepare_latent_image_ids=FluxPipeline._prepare_latent_image_ids,
        scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True))
    x = torch.arange(256.).reshape(1, 16, 4, 4)
    predicted = model.predict(x, torch.tensor(.54321), (torch.zeros(1, 4, 8), torch.zeros(1, 8), torch.zeros(4, 3)))
    assert torch.equal(x, predicted)
    assert captured['hidden_states'].shape == (1, 4, 64)
    assert float(captured['timestep'][0]) == pytest.approx(.54321)
    assert float(captured['guidance'][0]) == 3.5
    sigmas = shifted_schedule(model.pipe, 10, 512, 'cpu')
    assert len(sigmas) == 11 and float(sigmas[-1]) == 0
    assert not torch.allclose(sigmas[:-1], torch.linspace(1, .1, 10))


def test_config_fixed_global_budget_and_validation():
    cfg = FluxConfig(reward='hpsv2', dataset='unused')
    assert cfg.budget() == dict(images=1152, centers=64, pair_images=128, clean_images=1024)
    for world in (1, 4, 8):
        cfg.validate(world)
    with pytest.raises(ValueError):
        FluxConfig(reward='pickscore', dataset='unused').validate()
    with pytest.raises(ValueError):
        FluxConfig(reward='hpsv2', dataset='unused', action_step=10).validate()


def test_euler_matches_native_scheduler():
    from diffusers import FluxPipeline, FlowMatchEulerDiscreteScheduler
    pipe = SimpleNamespace(scheduler=FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True), vae_scale_factor=8)
    sigmas = shifted_schedule(pipe, 10, 512, 'cpu')
    expected = torch.randn(1, 16, 4, 4)
    actual = expected.clone()
    for i, timestep in enumerate(pipe.scheduler.timesteps):
        velocity = torch.sin(actual)
        actual = euler_step(actual, velocity, sigmas[i], sigmas[i + 1])
        expected = pipe.scheduler.step(velocity, timestep, expected, return_dict=False)[0]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
