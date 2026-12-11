from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path


@dataclass(frozen=True)
class FluxConfig:
    reward: str
    dataset: str
    model: str = 'black-forest-labs/FLUX.1-dev'
    revision: str = '45d95c497444bbaebe766e1528792fc9158c0c3a'
    method: str = 'ridex'
    prompts_per_epoch: int = 32
    clean_per_prompt: int = 32
    centers_per_prompt: int = 2
    steps: int = 10
    resolution: int = 512
    sequence_length: int = 128
    guidance_embedding: float = 3.5
    action_step: int = 8
    action_radius: float = 0.005
    learning_rate: float = 3e-4
    implicit_beta: float = 1.0
    kl_weight: float = 1e-4
    local_update_ratio: float = 0.1
    max_grad_norm: float = 1.0
    lora_rank: int = 32
    lora_alpha: int = 64
    epochs: int = 500
    seed: int = 42
    save_freq: int = 10
    eval_freq: int = 10
    eval_steps: int = 28
    eval_prompts: int = 256
    wandb_project: str = 'ridex-flux1dev'
    wandb_entity: str = ''
    wandb_mode: str = 'online'

    def validate(self, world=1):
        if self.reward != 'hpsv2' or self.method not in ('ridex', 'nft'):
            raise ValueError('This release supports RiDEx or NFT with HPSv2.1.')
        for key in ('prompts_per_epoch', 'clean_per_prompt', 'steps',
                    'resolution', 'sequence_length', 'epochs', 'save_freq', 'eval_freq',
                    'eval_steps', 'eval_prompts', 'lora_rank', 'lora_alpha'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f'{key} must be a positive integer.')
        if type(self.centers_per_prompt) is not int or self.centers_per_prompt < 0:
            raise ValueError('centers_per_prompt must be a nonnegative integer.')
        if self.method == 'nft' and (self.centers_per_prompt != 0 or self.local_update_ratio != 0):
            raise ValueError('Standard NFT requires zero centers and zero local update ratio.')
        if self.method == 'ridex' and self.centers_per_prompt == 0:
            raise ValueError('RiDex requires at least one exploration center.')
        if not 1 <= world <= self.prompts_per_epoch or self.centers_per_prompt > self.clean_per_prompt:
            raise ValueError('Invalid world size or number of centers.')
        if self.resolution % 16 or not 0 <= self.action_step < self.steps:
            raise ValueError('Invalid FLUX image size or injection index.')
        if not 1 <= self.sequence_length <= 512:
            raise ValueError('FLUX T5 sequence length must be between 1 and 512.')
        for key in ('action_radius', 'learning_rate', 'implicit_beta', 'max_grad_norm', 'guidance_embedding'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'Invalid {key}.')
        if not 0 <= self.local_update_ratio <= 1 or not math.isfinite(self.local_update_ratio):
            raise ValueError('Invalid local_update_ratio.')
        if self.kl_weight < 0 or not math.isfinite(self.kl_weight) or self.action_radius >= 1:
            raise ValueError('Invalid KL weight or radius.')
        if self.wandb_mode not in ('online', 'offline', 'disabled'):
            raise ValueError('Invalid W&B mode.')

    def images_per_prompt(self):
        return self.clean_per_prompt + 2 * self.centers_per_prompt

    def budget(self):
        centers = self.prompts_per_epoch * self.centers_per_prompt
        return {'images': self.prompts_per_epoch * self.images_per_prompt(),
                'centers': centers, 'pair_images': centers * 2,
                'clean_images': self.prompts_per_epoch * self.clean_per_prompt}

    def to_dict(self):
        return asdict(self)


def load_config(path):
    data = json.loads(Path(path).read_text())
    data.setdefault('wandb_entity', os.environ.get('WANDB_ENTITY', ''))
    unknown = set(data) - {f.name for f in fields(FluxConfig)}
    if unknown:
        raise ValueError(f'Unknown fields: {sorted(unknown)}')
    cfg = FluxConfig(**data)
    cfg.validate()
    return cfg
