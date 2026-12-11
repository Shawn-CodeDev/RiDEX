"""Durable epoch logging and exact-resume LoRA checkpoint helpers."""
import copy
import json
import math
import os
import tempfile
import uuid
from pathlib import Path

import torch


def _json_value(value):
    """Convert ordinary config/metric values to strict JSON-compatible data."""
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "item"):
        return _json_value(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"value is not finite JSON data: {value!r}")


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(_json_value(value), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return copy.deepcopy(default)


class Journal:
    """One-row-per-epoch W&B run with a durable local upload outbox."""

    def __init__(self, run_dir, config_dict, resume=False, max_epoch=None, *, _wandb=None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_path = self.run_dir / "run.json"
        self.epochs_path = self.run_dir / "epochs.json"
        self.outbox_path = self.run_dir / "outbox.json"
        self.config = _json_value(config_dict)
        self.mode = self.config.get("wandb_mode", "online")
        if self.mode not in ("online", "offline", "disabled"):
            raise ValueError("wandb_mode must be online, offline, or disabled")
        self.project = self.config.get("wandb_project", "ridex-flux1dev")
        self.entity = self.config.get("wandb_entity") or None
        saved = _read_json(self.run_path, None)
        if resume:
            if not isinstance(saved, dict) or not saved.get("run_id"):
                raise FileNotFoundError("resume requires an existing run.json with a W&B run ID")
            self.run_id = saved["run_id"]
            for key, expected in (("project", self.project), ("entity", self.entity), ("mode", self.mode)):
                if saved.get(key) != expected:
                    raise ValueError(f"W&B {key} differs from persisted run metadata")
        else:
            if saved is not None:
                raise FileExistsError("run metadata already exists; use resume=True")
            self.run_id = uuid.uuid4().hex
            _atomic_json(self.run_path, {"run_id": self.run_id, "project": self.project,
                                         "entity": self.entity, "mode": self.mode})

        self.records = _read_json(self.epochs_path, {})
        self.outbox = _read_json(self.outbox_path, {})
        if not isinstance(self.records, dict) or not isinstance(self.outbox, dict):
            raise ValueError("journal records and outbox must be JSON objects")
        self.records = {str(int(k)): v for k, v in self.records.items()}
        self.outbox = {str(int(k)): v for k, v in self.outbox.items()}
        if max_epoch is not None:
            if type(max_epoch) is not int or max_epoch < 0:
                raise ValueError("max_epoch must be a nonnegative integer")
            local_epoch = max((int(k) for k in self.records), default=-1)
            if local_epoch > max_epoch:
                raise ValueError(f"local journal epoch {local_epoch} is newer than checkpoint epoch {max_epoch}")
        self._wandb_module = _wandb
        self._wandb_run = None
        self._cloud_epoch = -1
        self._enqueued = set()
        if self.mode != "disabled":
            wb = self._wandb()
            try:
                self._wandb_run = wb.init(project=self.project, entity=self.entity, id=self.run_id,
                                          name=self.run_dir.name,
                                          resume="must" if resume else "never", mode=self.mode,
                                          config=self.config)
                sdk_run_id = getattr(self._wandb_run, "id", None)
                if resume and self.mode == "online" and sdk_run_id and sdk_run_id != self.run_id:
                    raise RuntimeError(f"W&B resumed run {sdk_run_id}, expected persisted run {self.run_id}")
            except Exception as exc:
                if resume and self.mode == "online":
                    raise RuntimeError(f"Could not resume existing online W&B run {self.run_id}; refusing to create a replacement") from exc
                raise
            wb.define_metric("epoch")
            wb.define_metric("*", step_metric="epoch")
            if resume and self.mode == "online":
                try:
                    self._cloud_epoch = self._query_cloud_epoch(wb)
                except Exception as exc:
                    raise RuntimeError(f"Could not find/read existing online W&B run {self.run_id}; refusing to create a replacement") from exc
                if max_epoch is not None and self._cloud_epoch > max_epoch:
                    raise ValueError(f"W&B history epoch {self._cloud_epoch} is newer than checkpoint epoch {max_epoch}")
                # The epoch ledger is authoritative. Rebuild the upload queue
                # from it, recovering a crash between ledger and queue writes.
                self.outbox = {key: value for key, value in self.records.items()
                               if int(key) > self._cloud_epoch}
                _atomic_json(self.outbox_path, self.outbox)
        self._flush_outbox()

    def _wandb(self):
        if self._wandb_module is None:
            import wandb
            self._wandb_module = wandb
        return self._wandb_module

    def _query_cloud_epoch(self, wb):
        api = wb.Api()
        entity = self.entity or self._entity_name(getattr(self._wandb_run, "entity", None))
        path = f"{entity + '/' if entity else ''}{self.project}/{self.run_id}"
        remote = api.run(path)
        if self.entity is None:
            self.entity = self._entity_name(getattr(remote, "entity", None)) or entity
        history = remote.scan_history(keys=["epoch", "_step"], page_size=500)
        completed = []
        for row in history:
            value = row.get("epoch")
            if value is None:
                value = row.get("_step")
            if value is not None:
                completed.append(int(value))
        return max(completed, default=-1)

    @staticmethod
    def _entity_name(entity):
        if entity is None:
            return None
        return getattr(entity, "name", entity)

    def _persist(self):
        _atomic_json(self.epochs_path, self.records)
        _atomic_json(self.outbox_path, self.outbox)

    def _send(self, epoch, record):
        if self.mode == "disabled" or (self.mode == "online" and epoch <= self._cloud_epoch):
            self.outbox.pop(str(epoch), None)
            self._persist()
            return
        if str(epoch) in self._enqueued:
            return
        self._wandb_run.log(record, step=epoch, commit=True)
        self._enqueued.add(str(epoch))
        if self.mode != "online":
            self.outbox.pop(str(epoch), None)
            self._persist()

    def _flush_outbox(self):
        for key in sorted(self.outbox, key=int):
            epoch = int(key)
            self._send(epoch, self.outbox[key])
        self._persist()

    def log(self, epoch, metrics):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if not isinstance(metrics, dict) or "epoch" in metrics:
            raise ValueError("metrics must be a mapping and cannot replace epoch")
        record = {"epoch": epoch, **_json_value(metrics)}
        key = str(epoch)
        if key in self.records:
            if self.records[key] != record:
                raise ValueError(f"epoch {epoch} already exists with different metrics")
            if key in self.outbox:
                self._send(epoch, self.outbox[key])
            return False
        if self.records and epoch <= max(map(int, self.records)):
            raise ValueError("epochs must be strictly increasing")
        # Persist the record and outbox before attempting any remote operation.
        self.records[key] = record
        self.outbox[key] = record
        self._persist()
        self._send(epoch, record)
        return True

    def close(self):
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None


def _scientific_config(config):
    value = _json_value(config)
    value.pop("epochs", None)
    value.pop("wandb_mode", None)
    return value


def _adapter_state(model):
    result = {}
    for name, parameter in model.named_parameters():
        if "lora_" in name and (".default." in name or ".old." in name):
            result[name] = parameter.detach().cpu().clone()
    if not result:
        raise ValueError("model has no named default/old LoRA parameters")
    return result


def save_checkpoint(path, model, optimizer, completed_epoch, config, calibration,
                    run_id, rng_states, metrics):
    if type(completed_epoch) is not int or completed_epoch < 0:
        raise ValueError("completed_epoch must be a nonnegative integer")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be a nonempty string")
    if not isinstance(rng_states, list) or not rng_states:
        raise ValueError("rng_states must contain gathered rank-specific RNG states")
    model_state = _adapter_state(model)
    payload = {
        "schema": "ridex-flux-checkpoint-v1",
        "completed_epoch": completed_epoch,
        "model_state": model_state,
        "model_shapes": {k: list(v.shape) for k, v in model_state.items()},
        "optimizer_state": optimizer.state_dict(),
        "config": _json_value(config),
        "calibration": _json_value(calibration),
        "run_id": run_id,
        "rng_states": rng_states,
        "metrics": _json_value(metrics),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, model, optimizer, config, calibration, run_id):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "ridex-flux-checkpoint-v1":
        raise ValueError("unsupported checkpoint schema")
    if _scientific_config(payload["config"]) != _scientific_config(config):
        raise ValueError("checkpoint scientific config differs")
    if payload["calibration"] != _json_value(calibration):
        raise ValueError("checkpoint calibration differs")
    if payload["run_id"] != run_id:
        raise ValueError("checkpoint W&B run ID differs")
    current = _adapter_state(model)
    saved = payload["model_state"]
    if set(current) != set(saved):
        raise ValueError("checkpoint adapter parameter names differ")
    for name, parameter in current.items():
        if list(parameter.shape) != payload["model_shapes"].get(name) or parameter.shape != saved[name].shape:
            raise ValueError(f"checkpoint adapter shape differs for {name}")
    with torch.no_grad():
        named = dict(model.named_parameters())
        for name, value in saved.items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))
    optimizer.load_state_dict(payload["optimizer_state"])
    return payload
