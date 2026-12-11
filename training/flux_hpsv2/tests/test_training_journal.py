import importlib.util
from pathlib import Path

import pytest
import torch


_path = Path(__file__).resolve().parents[1] / "ridex_flux" / "journal.py"
_spec = importlib.util.spec_from_file_location("ridex_flux_journal", _path)
journal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(journal)


class FakeRun:
    def __init__(self, step=-1, fail_logs=0):
        self.step = step
        self.fail_logs = fail_logs
        self.rows = []
        self.finished = False

    def log(self, row, step, commit=False):
        if self.fail_logs:
            self.fail_logs -= 1
            raise RuntimeError("temporary upload failure")
        if not commit:
            return
        self.rows.append((step, dict(row)))
        self.step = max(self.step, step + 1)  # SDK Run.step is next writable step.

    def finish(self):
        self.finished = True


def test_epoch_zero_is_committed_without_waiting_for_next_epoch(tmp_path):
    wb = FakeWandb()
    j = journal.Journal(tmp_path, {"wandb_mode": "online"}, _wandb=wb)
    j.log(0, {"eval_reward_avg": 0.5})
    assert wb.run_obj.rows == [(0, {"epoch": 0, "eval_reward_avg": 0.5})]
    assert not wb.run_obj.finished


class FakeWandb:
    def __init__(self, run=None, api_step=-1, history=None, sdk_entity=None, missing_run=False):
        self.run_obj = run or FakeRun()
        self.api_step = api_step
        self.history = history
        self.sdk_entity = sdk_entity
        self.missing_run = missing_run
        self.init_args = []
        self.metrics = []

    def init(self, **kwargs):
        self.init_args.append(kwargs)
        if self.sdk_entity is not None:
            self.run_obj.entity = self.sdk_entity
        return self.run_obj

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def Api(self):
        owner = self
        class API:
            def run(self, path):
                owner.api_path = path
                if owner.missing_run:
                    raise KeyError("run not found")
                rows = owner.history
                if rows is None:
                    rows = [{"epoch": step, "_step": step} for step, _ in owner.run_obj.rows]
                entity = type("Entity", (), {"name": "team"})()
                return type("Remote", (), {
                    "step": owner.api_step,
                    "entity": entity,
                    "scan_history": lambda self, **kwargs: iter(rows),
                })()
        return API()


def test_journal_persists_id_logs_one_row_and_rejects_changed_duplicate(tmp_path):
    wb = FakeWandb()
    config = {"wandb_project": "p", "wandb_entity": "team", "wandb_mode": "online"}
    j = journal.Journal(tmp_path, config, _wandb=wb)
    run_id = j.run_id
    assert j.log(2, {"loss": 1.25}) is True
    assert j.log(2, {"loss": 1.25}) is False
    assert wb.run_obj.rows == [(2, {"epoch": 2, "loss": 1.25})]
    assert (tmp_path / "run.json").exists()
    with pytest.raises(ValueError, match="different metrics"):
        j.log(2, {"loss": 8})
    j.close()
    assert wb.run_obj.finished
    resumed = journal.Journal(tmp_path, config, resume=True, max_epoch=2, _wandb=wb)
    assert resumed.run_id == run_id
    assert wb.api_path == f"team/p/{run_id}"
    assert wb.metrics == [(('epoch',), {}), (('*',), {"step_metric": "epoch"})] * 2


def test_resume_flushes_durable_outbox_and_does_not_duplicate_cloud_step(tmp_path):
    config = {"wandb_mode": "online"}
    failing = FakeWandb(FakeRun(fail_logs=1))
    j = journal.Journal(tmp_path, config, _wandb=failing)
    with pytest.raises(RuntimeError, match="temporary"):
        j.log(3, {"score": 0.7})
    assert "3" in journal._read_json(tmp_path / "outbox.json", {})

    retry = FakeWandb(FakeRun(), api_step=4, history=[{"epoch": 2, "_step": 2}])
    resumed = journal.Journal(tmp_path, config, resume=True, max_epoch=3, _wandb=retry)
    assert retry.run_obj.rows == [(3, {"epoch": 3, "score": 0.7})]
    assert journal._read_json(tmp_path / "outbox.json", {}) == {"3": {"epoch": 3, "score": 0.7}}

    already = FakeWandb(FakeRun(), api_step=4,
                        history=[{"epoch": 2, "_step": 2}, {"epoch": 3, "_step": 3}])
    journal.Journal(tmp_path, config, resume=True, max_epoch=3, _wandb=already)
    assert already.run_obj.rows == []
    assert journal._read_json(tmp_path / "outbox.json", {}) == {}


def test_next_sdk_step_does_not_override_last_actual_cloud_epoch(tmp_path):
    config = {"wandb_mode": "online"}
    journal.Journal(tmp_path, config, _wandb=FakeWandb())
    wb = FakeWandb(FakeRun(step=11), api_step=12,
                   history=[{"epoch": 11, "_step": 11}])
    resumed = journal.Journal(tmp_path, config, resume=True, max_epoch=11, _wandb=wb)
    assert resumed._cloud_epoch == 11
    assert wb.run_obj.rows == []


def test_resume_uses_sdk_entity_when_config_entity_is_empty(tmp_path):
    config = {"wandb_project": "p", "wandb_entity": "", "wandb_mode": "online"}
    journal.Journal(tmp_path, config, _wandb=FakeWandb())
    wb = FakeWandb(FakeRun(), sdk_entity="resolved-team")
    journal.Journal(tmp_path, config, resume=True, max_epoch=0, _wandb=wb)
    assert wb.api_path.startswith("resolved-team/p/")


def test_epoch_ledger_recovers_missing_or_stale_outbox(tmp_path):
    config = {"wandb_mode": "online"}
    journal.Journal(tmp_path, config, _wandb=FakeWandb())
    record = {"epoch": 5, "loss": 0.25}
    journal._atomic_json(tmp_path / "epochs.json", {"5": record})
    journal._atomic_json(tmp_path / "outbox.json", {})
    wb = FakeWandb(FakeRun(), history=[{"epoch": 4, "_step": 4}])
    journal.Journal(tmp_path, config, resume=True, max_epoch=5, _wandb=wb)
    assert wb.run_obj.rows == [(5, record)]
    assert journal._read_json(tmp_path / "outbox.json", {}) == {"5": record}


def test_cloud_ahead_of_checkpoint_is_rejected(tmp_path):
    cfg = {"wandb_mode": "online"}
    journal.Journal(tmp_path, cfg, _wandb=FakeWandb())
    with pytest.raises(ValueError, match="newer than checkpoint"):
        journal.Journal(tmp_path, cfg, resume=True, max_epoch=4,
                        _wandb=FakeWandb(api_step=5, history=[{"epoch": 5, "_step": 5}]))


def test_local_journal_ahead_of_checkpoint_rejected_before_wandb_init(tmp_path):
    cfg = {"wandb_mode": "online"}
    journal.Journal(tmp_path, cfg, _wandb=FakeWandb())
    journal._atomic_json(tmp_path / "epochs.json", {"6": {"epoch": 6, "loss": 1}})
    wb = FakeWandb()
    with pytest.raises(ValueError, match="local journal epoch"):
        journal.Journal(tmp_path, cfg, resume=True, max_epoch=5, _wandb=wb)
    assert wb.init_args == []


def test_online_resume_missing_cloud_run_fails_clearly(tmp_path):
    cfg = {"wandb_mode": "online"}
    journal.Journal(tmp_path, cfg, _wandb=FakeWandb())
    with pytest.raises(RuntimeError, match="refusing to create a replacement"):
        journal.Journal(tmp_path, cfg, resume=True, _wandb=FakeWandb(missing_run=True))


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_non_online_modes_do_not_query_remote_and_keep_local_record(tmp_path, mode):
    wb = FakeWandb()
    j = journal.Journal(tmp_path, {"wandb_mode": mode}, _wandb=wb)
    j.log(0, {"metric": 1})
    assert journal._read_json(tmp_path / "epochs.json", {})["0"]["metric"] == 1
    assert not hasattr(wb, "api_path")
    if mode == "disabled":
        assert wb.init_args == []


class Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({
            "default": torch.nn.Linear(2, 2, bias=False),
            "old": torch.nn.Linear(2, 2, bias=False),
        })


def test_checkpoint_restores_named_adapters_and_optimizer(tmp_path):
    model = Adapter()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    optimizer.param_groups[0]["lr"] = 0.03
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    optimizer.step()
    params = {name: value.detach().clone() for name, value in model.named_parameters()}
    config = {"learning_rate": 0.02, "epochs": 10, "wandb_mode": "online", "wandb_project": "p"}
    calibration = {"schema": "fixed", "weights": {"x": 1.0}}
    path = tmp_path / "checkpoint.pt"
    journal.save_checkpoint(path, model, optimizer, 4, config, calibration,
                            "run-123", [{"cpu": torch.tensor([1, 2])}], {"loss": 0.2})
    with torch.no_grad():
        for param in model.parameters():
            param.add_(99)
    restored_optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    restored_optimizer.param_groups[0]["lr"] = 0.09
    payload = journal.load_checkpoint(
        path, model, restored_optimizer,
        {**config, "epochs": 20, "wandb_mode": "offline"}, calibration, "run-123")
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, params[name])
    assert payload["completed_epoch"] == 4
    assert payload["rng_states"][0]["cpu"].tolist() == [1, 2]
    assert restored_optimizer.param_groups[0]["lr"] == pytest.approx(0.03)
    assert restored_optimizer.state


def test_checkpoint_rejects_changed_scientific_config_and_run_id(tmp_path):
    model = Adapter()
    optimizer = torch.optim.AdamW(model.parameters())
    config = {"resolution": 512, "epochs": 10, "wandb_mode": "online"}
    calibration = {"x": 1}
    path = tmp_path / "checkpoint.pt"
    journal.save_checkpoint(path, model, optimizer, 0, config, calibration,
                            "r", [{"cpu": torch.zeros(1)}], {})
    with pytest.raises(ValueError, match="scientific config"):
        journal.load_checkpoint(path, model, optimizer, {**config, "resolution": 768}, calibration, "r")
    with pytest.raises(ValueError, match="run ID"):
        journal.load_checkpoint(path, model, optimizer, config, calibration, "other")
