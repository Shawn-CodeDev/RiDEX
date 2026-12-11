"""FLUX packed-token interface; states and solver arithmetic remain float32.

The scalar guidance embedding is NOT a true CFG interpolation coefficient.
Preference directions come from the terminal reward gradient.
"""
import gc

import numpy as np
import torch

from .runtime import adapter_items, select_policy


LORA_TARGETS = ['attn.to_k', 'attn.to_q', 'attn.to_v', 'attn.to_out.0',
                'attn.add_k_proj', 'attn.add_q_proj', 'attn.add_v_proj', 'attn.to_add_out',
                'ff.net.0.proj', 'ff.net.2', 'ff_context.net.0.proj', 'ff_context.net.2']


def shifted_schedule(pipe, steps, resolution, device):
    from diffusers.pipelines.flux.pipeline_flux import calculate_shift
    image_seq_len = (resolution // (pipe.vae_scale_factor * 2)) ** 2
    config = pipe.scheduler.config
    mu = calculate_shift(image_seq_len, config.base_image_seq_len,
                         config.max_image_seq_len, config.base_shift, config.max_shift)
    pipe.scheduler.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), device=device, mu=mu)
    sigmas = pipe.scheduler.sigmas.detach().to(device=device, dtype=torch.float32).clone()
    if len(sigmas) != steps + 1 or not torch.all(sigmas[:-1] > sigmas[1:]):
        raise ValueError('FLUX sigma schedule must decrease to zero.')
    return sigmas


def euler_step(state, velocity, sigma, next_sigma):
    return state.float() + (next_sigma - sigma).to(state.device).float() * velocity.float()


class FluxModel:
    def __init__(self, cfg, device, progress=None):
        from diffusers import FluxPipeline
        from peft import LoraConfig, get_peft_model
        self.cfg, self.device = cfg, device
        torch.manual_seed(cfg.seed)
        self.pipe = FluxPipeline.from_pretrained(cfg.model, revision=cfg.revision,
            torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
        self.pipe.set_progress_bar_config(disable=True)
        if not self.pipe.transformer.config.guidance_embeds:
            raise ValueError('Expected FLUX.1-dev with guidance embeddings.')
        lora = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha,
                         init_lora_weights='gaussian', target_modules=LORA_TARGETS)
        self.pipe.transformer = get_peft_model(self.pipe.transformer, lora)
        self.pipe.transformer.add_adapter('old', lora)
        current, old = adapter_items(self.pipe, 'default'), adapter_items(self.pipe, 'old')
        if [n.replace('.default.', '.old.') for n, _ in current] != [n for n, _ in old]:
            raise RuntimeError('Old/current LoRA mapping differs.')
        with torch.no_grad():
            for (_, target), (_, value) in zip(old, current):
                value.data = value.data.float()
                target.data = value.data.clone()
        self.pipe.transformer.enable_gradient_checkpointing()
        self.pipe.vae.to(dtype=torch.float32).requires_grad_(False).eval()
        self.pipe.vae.enable_gradient_checkpointing()
        self.pipe.vae.enable_slicing()
        self.encoders = [self.pipe.text_encoder, self.pipe.text_encoder_2]
        for encoder in self.encoders:
            encoder.eval().requires_grad_(False).to('cpu', dtype=torch.bfloat16)
        self.cache = {}
        self.optimizer = torch.optim.AdamW([p for _, p in current], lr=cfg.learning_rate,
            betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
        self.select('old')
        if progress:
            progress.update('model_load', detail='flux_adapters_ready')

    def select(self, policy, training=False):
        select_policy(self.pipe, policy, training)

    def prepare(self, prompts):
        prompts = list(dict.fromkeys([''] + list(prompts)))
        missing = [p for p in prompts if p not in self.cache]
        identities = [id(p) for _, p in adapter_items(self.pipe, 'default')]
        if missing:
            self.pipe.transformer.to('cpu')
            self.pipe.vae.to('cpu')
            gc.collect()
            torch.cuda.empty_cache()
            for encoder in self.encoders:
                encoder.to(self.device)
            with torch.no_grad():
                for prompt in missing:
                    embeds, pooled, ids = self.pipe.encode_prompt(prompt=prompt, prompt_2=prompt,
                        device=self.device, max_sequence_length=self.cfg.sequence_length)
                    self.cache[prompt] = (embeds.cpu(), pooled.cpu(), ids.cpu())
            for encoder in self.encoders:
                encoder.to('cpu')
            gc.collect()
            torch.cuda.empty_cache()
        # Preserve fp32 trainable masters and bf16 frozen base weights.
        self.pipe.transformer.to(self.device)
        self.pipe.vae.to(self.device)
        if identities != [id(p) for _, p in adapter_items(self.pipe, 'default')]:
            raise RuntimeError('Offload replaced optimizer parameters.')
        self.cache = {p: self.cache[p] for p in prompts}

    def conditioning(self, prompt):
        return tuple(x.to(self.device) for x in self.cache[prompt])

    def latent(self, seed):
        side = self.cfg.resolution // self.pipe.vae_scale_factor
        channels = self.pipe.transformer.config.in_channels // 4
        return torch.randn((1, channels, side, side), generator=torch.Generator().manual_seed(seed),
                           dtype=torch.float32).to(self.device)

    def schedule(self, steps=None):
        return shifted_schedule(self.pipe, steps or self.cfg.steps, self.cfg.resolution, self.device)

    def predict(self, state, sigma, conditioning):
        embeds, pooled, text_ids = conditioning
        batch, channels, height, width = state.shape
        tokens = self.pipe._pack_latents(state, batch, channels, height, width)
        ids = self.pipe._prepare_latent_image_ids(batch, height // 2, width // 2,
                                                  state.device, torch.bfloat16)
        timestep = torch.as_tensor(sigma, device=state.device, dtype=torch.float32).reshape(-1).expand(batch)
        guidance = torch.full((batch,), self.cfg.guidance_embedding, device=state.device, dtype=torch.float32)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=state.is_cuda):
            output = self.pipe.transformer(hidden_states=tokens.to(torch.bfloat16), timestep=timestep,
                guidance=guidance, pooled_projections=pooled.expand(batch, -1),
                encoder_hidden_states=embeds.expand(batch, -1, -1), txt_ids=text_ids, img_ids=ids,
                return_dict=False)[0]
        return self.pipe._unpack_latents(output.float(), self.cfg.resolution, self.cfg.resolution,
                                         self.pipe.vae_scale_factor)

    def decode(self, latent):
        cfg = self.pipe.vae.config
        image = self.pipe.vae.decode(latent.float() / cfg.scaling_factor + cfg.shift_factor,
                                     return_dict=False)[0]
        return (image / 2 + 0.5).clamp(0, 1)
