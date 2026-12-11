import copy
from dataclasses import replace

import pytest
import torch

from ridex_flux.config import FluxConfig
from ridex_flux.update import step_with_local_credit


def assert_optimizer_equal(left, right):
    for a, b in zip(left.param_groups, right.param_groups):
        for pa, pb in zip(a['params'], b['params']):
            torch.testing.assert_close(pa, pb, rtol=0, atol=0)
            assert left.state[pa].keys() == right.state[pb].keys()
            for key in left.state[pa]:
                torch.testing.assert_close(left.state[pa][key], right.state[pb][key], rtol=0, atol=0)


@pytest.mark.parametrize('zero', ['ratio', 'gradient'])
@pytest.mark.parametrize('amsgrad', [False, True])
def test_no_local_is_exact_native_nft_adamw(zero, amsgrad):
    ps = [torch.nn.Parameter(torch.tensor([.8, -.2], dtype=torch.float64)),
          torch.nn.Parameter(torch.tensor([1., 2., 3.], dtype=torch.float64))]
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    opt = torch.optim.AdamW([{'params': [ps[0]], 'lr': .03}, {'params': [ps[1]], 'lr': .01}],
                           betas=(.8, .95), eps=1e-7, weight_decay=.01, amsgrad=amsgrad)
    ref = torch.optim.AdamW([{'params': [qs[0]], 'lr': .03}, {'params': [qs[1]], 'lr': .01}],
                           betas=(.8, .95), eps=1e-7, weight_decay=.01, amsgrad=amsgrad)
    gen = torch.Generator().manual_seed(7)
    for _ in range(4):
        gn = [torch.randn(p.shape, dtype=p.dtype, generator=gen) for p in ps]
        gf = [torch.zeros_like(p) if zero == 'gradient' else torch.ones_like(p) * 1e4 for p in ps]
        report = step_with_local_credit(opt, ps, gn, gf, .2, 0. if zero == 'ratio' else .1)
        for p, g in zip(qs, gn):
            p.grad = g.clone()
        torch.nn.utils.clip_grad_norm_(qs, .2)
        ref.step()
        ref.zero_grad(set_to_none=True)
        assert_optimizer_equal(opt, ref)
        assert report['update/local_applied_norm'] == 0
        assert all(p.grad is None for p in ps)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('factor', [1., 100., 1e8])
def test_actual_step_budget_survives_adam_anisotropy(dtype, factor):
    p = torch.nn.Parameter(torch.tensor([.1, -.2, .3], dtype=dtype))
    q = torch.nn.Parameter(p.detach().clone())
    opt = torch.optim.AdamW([p], lr=.003, weight_decay=0.)
    ref = torch.optim.AdamW([q], lr=.003, weight_decay=0.)
    for epoch in range(4):
        gn = torch.tensor([1., 1e-7, -.02], dtype=dtype) * (epoch+1)
        gf = torch.tensor([-5., 30., 2.], dtype=dtype) * factor
        before = p.detach().clone()
        q.data.copy_(before)
        report = step_with_local_credit(opt, [p], [gn], [gf], 1., .1)
        q.grad = gn.clone()
        torch.nn.utils.clip_grad_norm_([q], 1.)
        ref.step()
        ref.zero_grad(set_to_none=True)
        dn = q.detach().double() - before.double()
        correction = p.detach().double() - q.detach().double()
        total = p.detach().double() - before.double()
        assert correction.norm() <= .10002 * dn.norm()
        assert torch.dot(correction, dn) >= -1e-5 * dn.square().sum()
        assert torch.dot(total, dn) >= .99999 * dn.square().sum()
        assert report['update/local_applied_ratio'] <= .10002
        assert report['update/total_nft_cosine'] >= .9949
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(opt.state[p][key], ref.state[q][key], rtol=0, atol=0)


def test_exactly_opposed_local_is_removed():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt = torch.optim.AdamW([p], lr=.01, weight_decay=0.)
    gn = torch.ones_like(p)
    report = step_with_local_credit(opt, [p], [gn], [-gn * 20], 10., .1)
    assert report['update/local_conflict'] == 1
    assert report['update/local_conflict_removed_norm'] > 0
    assert report['update/local_applied_norm'] < 1e-12


def test_zero_nft_step_cannot_create_local_step():
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    opt = torch.optim.AdamW([p], lr=.01, weight_decay=0.)
    before = p.detach().clone()
    report = step_with_local_credit(opt, [p], [torch.zeros_like(p)], [torch.ones_like(p)], 1., .1)
    torch.testing.assert_close(p, before, rtol=0, atol=0)
    assert report['parameter_update_norm'] == 0


def test_resume_preserves_optimizer_and_correction():
    p = torch.nn.Parameter(torch.tensor([.3, .4], dtype=torch.float64))
    opt = torch.optim.AdamW([p], lr=.003)
    gn, gf = torch.tensor([.2, .5], dtype=p.dtype), torch.tensor([-.3, .8], dtype=p.dtype)
    step_with_local_credit(opt, [p], [gn], [gf], 1., .1)
    q = torch.nn.Parameter(p.detach().clone())
    resumed = torch.optim.AdamW([q], lr=.003)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    a = step_with_local_credit(opt, [p], [gn], [gf], 1., .1)
    b = step_with_local_credit(resumed, [q], [gn], [gf], 1., .1)
    assert a == b
    assert_optimizer_equal(opt, resumed)


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_nonfinite_local_fails_before_parameter_change(bad):
    p = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.AdamW([p])
    with pytest.raises(FloatingPointError):
        step_with_local_credit(opt, [p], [torch.ones_like(p)], [torch.full_like(p, bad)], 1., .1)
    assert not opt.state
    torch.testing.assert_close(p, torch.ones_like(p), rtol=0, atol=0)


@pytest.mark.parametrize('value', [-.1, 1.1, float('nan'), float('inf')])
def test_config_rejects_invalid_local_ratio(value):
    with pytest.raises(ValueError, match='local_update_ratio'):
        replace(FluxConfig(reward='hpsv2', dataset='unused'), local_update_ratio=value).validate()


def test_gradient_inputs_are_not_modified():
    p = torch.nn.Parameter(torch.zeros(2))
    gn, gf = torch.tensor([3., 4.]), torch.tensor([20., -30.])
    original = [gn.clone(), gf.clone()]
    opt = torch.optim.AdamW([p])
    step_with_local_credit(opt, [p], [gn], [gf], .1, .1)
    torch.testing.assert_close(gn, original[0], rtol=0, atol=0)
    torch.testing.assert_close(gf, original[1], rtol=0, atol=0)


def test_float32_rounding_with_mixed_lora_magnitudes():
    gen = torch.Generator().manual_seed(19)
    values = torch.randn(32768, generator=gen) * torch.logspace(-7, -1, 32768)
    p = torch.nn.Parameter(values)
    opt = torch.optim.AdamW([p], lr=3e-4, weight_decay=1e-4)
    for _ in range(3):
        gn = torch.randn(p.shape, generator=gen) * torch.logspace(-9, -2, p.numel())
        gf = torch.randn(p.shape, generator=gen) * torch.logspace(-3, 3, p.numel())
        result = step_with_local_credit(opt, [p], [gn], [gf], 1., .1)
        assert result['update/local_applied_ratio'] <= .10002
        assert result['update/nft_projection_ratio'] >= .99998
        assert result['update/total_nft_cosine'] >= .9949
