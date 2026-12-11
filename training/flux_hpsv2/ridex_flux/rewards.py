"""Authenticated client for a single HPSv2 reward endpoint."""

import json
import os
from pathlib import Path
import time

import numpy as np
import requests
import torch

from .wire import decode_payload, encode_payload


UNITS = {"hpsv2": "cosine"}


class SingleRewardClient:
    def __init__(self, endpoints, reward, ready_timeout=600):
        if reward not in UNITS:
            raise ValueError(f"Unsupported reward: {reward!r}")
        self.reward = reward
        deadline = time.monotonic() + ready_timeout
        while not Path(endpoints).is_file() and time.monotonic() < deadline:
            time.sleep(5)
        config = json.loads(Path(endpoints).read_text(encoding="utf-8"))
        if not isinstance(config, dict) or set(config) != {reward} or not isinstance(config[reward], str):
            raise ValueError("endpoint file must map only hpsv2 to a service URL")
        self.url = config[reward].rstrip("/")
        token = os.environ.get("RIDEX_SERVICE_TOKEN")
        if not token:
            raise ValueError("Set RIDEX_SERVICE_TOKEN for authenticated scorer requests")
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["Authorization"] = f"Bearer {token}"
        self.versions = {}
        while True:
            try:
                response = self.session.get(self.url + "/health", timeout=10)
                response.raise_for_status()
                health = response.json()
                if health.get("reward") != reward or health.get("unit") != UNITS[reward] or not health.get("gradient"):
                    raise ValueError("HPSv2 service reports incompatible reward, unit, or gradient support")
                self.versions[reward] = health["version"]
                break
            except (requests.RequestException, OSError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(10)
        self.reset_counts()

    def reset_counts(self):
        self.counts = {f"{self.reward}/{key}": 0 for key in
                       ("score_images", "gradient_images", "seconds", "retries")}

    def _request(self, operation, images, rows, sample_ids):
        if len(images) != len(rows) or len(rows) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("Images, rows, and unique sample IDs must align")
        prompts = [row["prompt"] for row in rows]
        values = images.detach().to(dtype=torch.float32, device="cpu").numpy()
        payload = encode_payload({"prompts": prompts, "sample_ids": sample_ids,
                                  "metadatas": [{} for _ in rows]}, {"images": values})
        began = time.monotonic()
        for attempt in range(3):
            try:
                response = self.session.post(self.url + "/" + operation, data=payload,
                    headers={"Content-Type": "application/octet-stream"}, timeout=900)
                if response.status_code >= 500 and response.status_code != 500 and attempt < 2:
                    self.counts[f"{self.reward}/retries"] += 1
                    time.sleep(2 ** attempt)
                    continue
                if not response.ok:
                    raise requests.HTTPError(
                        f"{self.reward}/{operation}: HTTP {response.status_code}: {response.text[:2000]}",
                        response=response)
                header, arrays = decode_payload(response.content)
                break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 2:
                    raise
                self.counts[f"{self.reward}/retries"] += 1
                time.sleep(2 ** attempt)
        scores = arrays.get("scores")
        if (header.get("reward") != self.reward or header.get("unit") != UNITS[self.reward]
                or header.get("version") != self.versions[self.reward]
                or header.get("sample_ids") != sample_ids
                or header.get("statuses") != ["ok"] * len(rows)
                or not isinstance(scores, np.ndarray) or scores.shape != (len(rows),)
                or not np.isfinite(scores).all()
                or (self.reward == "hpsv2" and (np.abs(scores) > 1.0).any())):
            raise ValueError("Malformed or misaligned HPSv2 response")
        self.counts[f"{self.reward}/{operation}_images"] += len(images)
        self.counts[f"{self.reward}/seconds"] += time.monotonic() - began
        return header, arrays

    def score(self, images, rows, sample_ids):
        header, arrays = self._request("score", images, rows, sample_ids)
        details = header.get("details")
        if not isinstance(details, list) or len(details) != len(sample_ids):
            raise ValueError("Invalid HPSv2 response details")
        return [{"sample_id": sample_id, "reward": float(score), "scores": {self.reward: float(score)},
                 "details": {self.reward: detail}}
                for sample_id, score, detail in zip(sample_ids, arrays["scores"], details)]

    def image_gradient(self, image, row, sample_id):
        if len(image) != 1:
            raise ValueError("Gradient requests use microbatch one")
        header, arrays = self._request("gradient", image, [row], [sample_id])
        gradient = arrays.get("image_grad")
        if not isinstance(gradient, np.ndarray) or gradient.shape != tuple(image.shape) or not np.isfinite(gradient).all():
            raise ValueError("Invalid HPSv2 image gradient")
        return torch.from_numpy(gradient.copy()).to(image.device), float(arrays["scores"][0])
