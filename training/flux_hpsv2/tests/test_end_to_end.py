import json
from http.server import HTTPServer
from threading import Thread
from types import SimpleNamespace

import torch

from ridex_flux.config import FluxConfig
from ridex_flux.data import group_advantages
from ridex_flux.evaluate import load_policy
from ridex_flux.journal import Journal, save_checkpoint
from ridex_flux.reward_server import RewardHandler
from ridex_flux.rewards import SingleRewardClient
from ridex_flux.train import collect, train_update
from test_flux_nft import ToyFlux
from test_reward_service import ToyScorer


def test_http_collection_credit_update_checkpoint_and_journal(tmp_path, monkeypatch):
    class Handler(RewardHandler):
        scorer = ToyScorer()
        token = 'local-test'

    class RGBFlux(ToyFlux):
        def latent(self, seed):
            return super().latent(seed).expand(-1, 3, -1, -1).clone()

    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv('RIDEX_SERVICE_TOKEN', 'local-test')
        endpoint = tmp_path / 'endpoints.json'
        endpoint.write_text(json.dumps({'hpsv2': f'http://127.0.0.1:{server.server_port}'}))
        client = SingleRewardClient(endpoint, 'hpsv2')
        cfg = FluxConfig(reward='hpsv2', dataset='unused', prompts_per_epoch=2,
                         clean_per_prompt=2, centers_per_prompt=1, steps=3,
                         action_step=1, wandb_mode='disabled')
        model = RGBFlux(cfg)
        progress = SimpleNamespace(update=lambda *a, **k: None)
        rows = [{'id': str(i), 'prompt': f'prompt {i}'} for i in range(2)]
        client.reset_counts()
        samples, centers, counts, sigmas = collect(cfg, model, client, rows, 0, 1, 1, progress)
        assert len(samples) == cfg.budget()['images'] == 8
        assert len(centers) == 2
        assert client.counts['hpsv2/score_images'] == 8
        assert client.counts['hpsv2/gradient_images'] == 2
        advantages = dict(zip([s['sample_id'] for s in samples],
                             group_advantages([s['group'] for s in samples], [s['reward'] for s in samples])))
        metrics = train_update(cfg, model, samples, centers, advantages, sigmas, 1, 1, progress)
        assert metrics['local_grad_norm'] > 0
        assert metrics['update/local_applied_ratio'] <= cfg.local_update_ratio + 1e-4
        config = dict(cfg.to_dict(), world_size=1)
        journal = Journal(tmp_path / 'run', config)
        journal.log(0, {'eval_reward_hpsv2': 28.})
        journal.log(1, metrics)
        checkpoint = tmp_path / 'policy.pt'
        save_checkpoint(checkpoint, model.pipe.transformer, model.optimizer, 1, config,
                        client.versions, journal.run_id, [{'cpu': torch.get_rng_state()}], metrics)
        second = RGBFlux(cfg)
        assert load_policy(second, checkpoint) == 1
        for a, b in zip(model.pipe.transformer.parameters(), second.pipe.transformer.parameters()):
            torch.testing.assert_close(a, b)
        journal.close()
        resumed = Journal(tmp_path / 'run', config, resume=True, max_epoch=1)
        assert resumed.log(1, metrics) is False
        resumed.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
