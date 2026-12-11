"""Authenticated HPSv2 score and image-gradient HTTP service."""

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from .wire import MAX_BYTES, decode_payload, encode_payload


class RewardHandler(BaseHTTPRequestHandler):
    scorer = None
    token = None

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))

    def _json(self, status, value):
        body = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self._json(404, {"error": "not found"})
        scorer = self.scorer
        self._json(200, {"reward": "hpsv2", "unit": scorer.unit, "version": scorer.version,
                         "gradient": callable(getattr(scorer, "continuous", None))})

    def do_POST(self):
        if self.path not in ("/score", "/gradient"):
            return self._json(404, {"error": "not found"})
        if self.headers.get("Authorization") != "Bearer " + self.token:
            return self._json(401, {"error": "unauthorized"})
        try:
            size = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            return self._json(400, {"error": "invalid content length"})
        if size < 0 or size > MAX_BYTES:
            return self._json(413, {"error": "request too large"})
        try:
            metadata, arrays = decode_payload(self.rfile.read(size))
            if set(arrays) != {"images"}:
                raise ValueError("expected only images array")
            images = arrays["images"]
            if (images.dtype != np.float32 or images.ndim != 4 or images.shape[1] != 3
                    or images.shape[0] < 1 or not np.isfinite(images).all()
                    or images.min() < 0 or images.max() > 1):
                raise ValueError("images must be finite float32 RGB BCHW in [0,1]")
            batch = images.shape[0]
            prompts, sample_ids = metadata.get("prompts"), metadata.get("sample_ids")
            metadatas = metadata.get("metadatas")
            if (not all(isinstance(v, list) and len(v) == batch for v in (prompts, sample_ids, metadatas))
                    or any(not isinstance(p, str) for p in prompts)
                    or any(not isinstance(key, str) for key in sample_ids)):
                raise ValueError("sample_ids, prompts, and metadatas must match batch size")
            if any(not isinstance(item, dict) for item in metadatas):
                raise ValueError("metadatas must contain objects")
            gradient = self.path == "/gradient"
            if batch > (1 if gradient else 4):
                raise ValueError("gradient batch max is 1; score batch max is 4")
            if gradient and not callable(getattr(self.scorer, "continuous", None)):
                raise ValueError("gradient endpoint unavailable")

            import torch
            tensor = torch.from_numpy(images.copy()).to(self.scorer.device)
            if gradient:
                tensor.requires_grad_(True)
                scores = self.scorer.continuous(tensor, prompts)
                if scores.shape != (batch,) or not torch.isfinite(scores).all():
                    raise ValueError("backend returned invalid scores")
                image_grad = torch.autograd.grad(scores.sum(), tensor)[0]
                if not torch.isfinite(image_grad).all():
                    raise ValueError("backend returned nonfinite image gradient")
                output = {"scores": scores.detach().float().cpu().numpy(),
                          "image_grad": image_grad.detach().float().cpu().numpy()}
                details = [{} for _ in range(batch)]
            else:
                with torch.no_grad():
                    values, details = self.scorer.score(tensor, prompts, metadatas)
                scores = np.asarray(values, dtype=np.float32)
                if scores.shape != (batch,) or not np.isfinite(scores).all() or len(details) != batch:
                    raise ValueError("backend returned invalid scores/details")
                output = {"scores": scores}
            response = {"reward": "hpsv2", "unit": self.scorer.unit,
                        "version": self.scorer.version, "sample_ids": sample_ids,
                        "statuses": ["ok"] * batch, "details": details}
            body = encode_payload(response, output)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"reward backend failed: {type(exc).__name__}: {exc}"})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="JSON object containing an hpsv2 settings object")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)

    from .runtime import require_compute
    require_compute()
    token = os.environ.get("RIDEX_SERVICE_TOKEN")
    if not token:
        parser.error("RIDEX_SERVICE_TOKEN must be set")
    with open(args.config, encoding="utf-8") as stream:
        configs = json.load(stream)
    if not isinstance(configs, dict) or not isinstance(configs.get("hpsv2"), dict):
        parser.error("config must contain an hpsv2 object")
    from .scorer import HPSv2Scorer
    RewardHandler.scorer = HPSv2Scorer(configs["hpsv2"], args.device)
    RewardHandler.token = token
    HTTPServer((args.host, args.port), RewardHandler).serve_forever()


if __name__ == "__main__":
    main()
