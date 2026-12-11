"""Load normalized prompt rows for one FLUX reward."""

import json
from pathlib import Path
import numpy as np


def load_rows(path, reward):
    if reward != "hpsv2":
        raise ValueError("This release supports HPSv2.")
    source = Path(path)
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty prompt dataset: {source}")
    seen = set()
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{source}: every row must be a JSON object")
        sample_id, prompt = row.get("id"), row.get("prompt")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"{source}: IDs must be nonempty and unique")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{source}: prompts must be nonempty strings")
        seen.add(sample_id)
        item = {"id": sample_id, "prompt": prompt}
        if "geneval_metadata" in row:
            raise ValueError(f"{source}: HPSv2 rows must not carry GenEval metadata")
        normalized.append(item)
    return normalized


def epoch_plan(cfg, rows, epoch):
    rng = np.random.default_rng(cfg.seed + epoch)
    if len(rows) < cfg.prompts_per_epoch:
        raise ValueError('Not enough distinct training prompts.')
    indices = rng.choice(len(rows), cfg.prompts_per_epoch, replace=False)
    seed_count = cfg.clean_per_prompt if cfg.method == 'ridex' else cfg.images_per_prompt()
    return [{'group': group, 'row': rows[int(index)],
             'seeds': rng.integers(0, 2**31, size=seed_count).tolist()}
            for group, index in enumerate(indices)]


def group_advantages(group_ids, rewards):
    groups, values = np.asarray(group_ids), np.asarray(rewards, dtype=np.float64)
    if groups.shape != values.shape or values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Invalid group rewards.')
    result = np.empty_like(values)
    scale = values.std() + 1e-4
    for group in np.unique(groups):
        mask = groups == group
        result[mask] = (values[mask] - values[mask].mean()) / scale
    return result


def train_seed(cfg, epoch, group, seed_slot, view):
    return (cfg.seed + 30_000_000 +
            (((epoch * cfg.prompts_per_epoch + group) * cfg.images_per_prompt() + seed_slot)
             * cfg.steps + view)) % (2**63 - 1)


def exploration_seed(cfg, epoch, group, slot):
    return cfg.seed + 80_000_000 + (epoch * cfg.prompts_per_epoch + group) * cfg.clean_per_prompt + slot
