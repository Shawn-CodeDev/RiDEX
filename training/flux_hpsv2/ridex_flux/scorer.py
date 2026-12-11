"""Differentiable HPSv2.1 image-reward scorer."""

from pathlib import Path

import torch
import torch.nn.functional as F


class HPSv2Scorer:
    unit = "cosine"

    def __init__(self, settings: dict, device: str):
        from hpsv2.src.open_clip import create_model, get_tokenizer

        for key in ("openclip_checkpoint", "hps_checkpoint"):
            if not settings.get(key) or not Path(settings[key]).is_file():
                raise FileNotFoundError(f"HPSv2 requires an existing {key} path")
        self.device = torch.device(device)
        self.model = create_model(
            "ViT-H-14", settings["openclip_checkpoint"], precision="fp32", device=device,
            jit=False, force_quick_gelu=False, force_custom_text=False,
            force_patch_dropout=False, force_image_size=None, pretrained_image=False,
            output_dict=True,
        )
        state = torch.load(settings["hps_checkpoint"], map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not isinstance(state.get("state_dict"), dict):
            raise ValueError("HPS checkpoint must contain a state_dict")
        self.model.load_state_dict(state["state_dict"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = get_tokenizer("ViT-H-14")
        visual = self.model.visual
        size = visual.image_size[0] if isinstance(visual.image_size, (tuple, list)) else visual.image_size
        self.size = int(size)
        self.mean = torch.tensor(
            getattr(visual, "image_mean", (0.48145466, 0.4578275, 0.40821073)), device=self.device
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            getattr(visual, "image_std", (0.26862954, 0.26130258, 0.27577711)), device=self.device
        ).view(1, 3, 1, 1)
        self.version = str(settings.get("version", "HPSv2.1"))

    def continuous(self, images, prompts):
        if (not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3
                or not images.is_floating_point() or not torch.isfinite(images).all()
                or images.numel() == 0 or images.min() < 0 or images.max() > 1):
            raise ValueError("images must be finite floating RGB NCHW in [0,1]")
        if not isinstance(prompts, (list, tuple)) or len(prompts) != len(images) or any(not isinstance(p, str) for p in prompts):
            raise ValueError("one text prompt is required per image")
        x = images.to(self.device)
        height, width = x.shape[-2:]
        scale = self.size / max(height, width)
        new_height, new_width = round(height * scale), round(width * scale)
        x = F.interpolate(x, (new_height, new_width), mode="bicubic", align_corners=False, antialias=True)
        pad_h, pad_w = self.size - new_height, self.size - new_width
        x = F.pad(x, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
        x = (x - self.mean) / self.std
        tokens = self.tokenizer(list(prompts)).to(self.device)
        image_features = F.normalize(self.model.encode_image(x), dim=-1)
        with torch.no_grad():
            text_features = F.normalize(self.model.encode_text(tokens), dim=-1)
        return (image_features * text_features).sum(-1)

    def score(self, images, prompts, metadatas):
        if len(metadatas) != len(prompts):
            raise ValueError("metadata/prompt count mismatch")
        scores = self.continuous(images, prompts).detach().float().cpu().tolist()
        return scores, [{} for _ in scores]
