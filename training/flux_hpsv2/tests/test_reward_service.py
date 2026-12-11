import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import HTTPServer
from unittest.mock import patch

import numpy as np
import torch

from ridex_flux.reward_server import RewardHandler
from ridex_flux.rewards import SingleRewardClient
from ridex_flux.wire import decode_payload, encode_payload


class ToyScorer:
    device = torch.device("cpu")
    unit = "cosine"
    version = "test"
    offset = 0.0

    def continuous(self, images, prompts):
        weights = images.new_tensor([0.2, -0.3, 0.5]).view(1, 3, 1, 1)
        return (images * weights).mean(dim=(1, 2, 3)) + self.offset

    def score(self, images, prompts, metadatas):
        return self.continuous(images, prompts).detach().tolist(), [{} for _ in prompts]


class RewardServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        RewardHandler.scorer = ToyScorer()
        RewardHandler.token = "test-token"
        cls.server = HTTPServer(("127.0.0.1", 0), RewardHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, path, body, token="test-token"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Content-Type": "application/octet-stream"}
        if token is not None:
            headers["Authorization"] = "Bearer " + token
        connection.request("POST", path, body=body, headers=headers)
        response = connection.getresponse()
        result = response.status, response.read()
        connection.close()
        return result

    def body(self, images):
        batch = len(images)
        return encode_payload({"prompts": ["test"] * batch,
                               "sample_ids": [f"id-{i}" for i in range(batch)],
                               "metadatas": [{} for _ in range(batch)]}, {"images": images})

    def make_client(self):
        directory = tempfile.TemporaryDirectory()
        endpoint_file = Path(directory.name) / "endpoints.json"
        endpoint_file.write_text(json.dumps({"hpsv2": f"http://127.0.0.1:{self.port}"}))
        token = patch.dict(os.environ, {"RIDEX_SERVICE_TOKEN": "test-token"})
        token.start()
        client = SingleRewardClient(endpoint_file, "hpsv2")
        return client, directory, token

    def test_gradient_matches_finite_difference(self):
        image = np.full((1, 3, 4, 4), 0.5, dtype=np.float32)
        status, body = self.post("/gradient", self.body(image))
        self.assertEqual(status, 200)
        header, arrays = decode_payload(body)
        self.assertEqual(header["unit"], "cosine")
        self.assertEqual(arrays["image_grad"].shape, image.shape)
        epsilon = 1e-3
        plus, minus = image.copy(), image.copy()
        plus[0, 1, 2, 3] += epsilon
        minus[0, 1, 2, 3] -= epsilon
        _, plus_body = self.post("/score", self.body(plus))
        _, minus_body = self.post("/score", self.body(minus))
        plus_score = decode_payload(plus_body)[1]["scores"][0]
        minus_score = decode_payload(minus_body)[1]["scores"][0]
        numerical = (plus_score - minus_score) / (2 * epsilon)
        self.assertAlmostEqual(float(arrays["image_grad"][0, 1, 2, 3]), float(numerical), places=5)

    def test_unauthorized_and_malformed_requests(self):
        valid = self.body(np.full((1, 3, 2, 2), 0.5, dtype=np.float32))
        self.assertEqual(self.post("/score", valid, token="wrong")[0], 401)
        self.assertEqual(self.post("/score", b"not-an-npz")[0], 400)
        wrong_dtype = self.body(np.full((1, 3, 2, 2), 0.5, dtype=np.float64))
        self.assertEqual(self.post("/score", wrong_dtype)[0], 400)

    def test_client_counts_reset_and_increment(self):
        client, directory, token = self.make_client()
        try:
            self.assertEqual(client.counts, {
                "hpsv2/score_images": 0, "hpsv2/gradient_images": 0,
                "hpsv2/seconds": 0, "hpsv2/retries": 0,
            })
            image = torch.full((1, 3, 2, 2), 0.5)
            client.score(image, [{"prompt": "test"}], ["one"])
            client.image_gradient(image, {"prompt": "test"}, "two")
            self.assertEqual(client.counts["hpsv2/score_images"], 1)
            self.assertEqual(client.counts["hpsv2/gradient_images"], 1)
            self.assertGreaterEqual(client.counts["hpsv2/seconds"], 0)
            self.assertEqual(client.counts["hpsv2/retries"], 0)
            client.reset_counts()
            self.assertTrue(all(value == 0 for value in client.counts.values()))
        finally:
            client.session.close()
            token.stop()
            directory.cleanup()

    def test_client_rejects_out_of_range_cosine(self):
        client, directory, token = self.make_client()
        RewardHandler.scorer.offset = 1.1
        try:
            with self.assertRaises(ValueError):
                client.score(torch.full((1, 3, 2, 2), 0.5), [{"prompt": "test"}], ["bad"])
        finally:
            RewardHandler.scorer.offset = 0.0
            client.session.close()
            token.stop()
            directory.cleanup()


if __name__ == "__main__":
    unittest.main()
