# Third-party notices

- Original RiDEx code is covered by the [repository MIT license](../../LICENSE).
- The negative-aware objective and HPS scorer follow and adapt
  [DiffusionNFT](https://github.com/NVlabs/DiffusionNFT).
  Copyright 2025 NVIDIA CORPORATION & AFFILIATES. Preserve the
  [Apache-2.0 license](Apache-2.0.txt) for these adaptations.
- FLUX interfaces use [Hugging Face Diffusers](https://github.com/huggingface/diffusers),
  licensed under Apache-2.0, and reference
  [Flow-GRPO](https://github.com/yifan123/flow_grpo), licensed under MIT.
  These packages are dependencies, not vendored model implementations.
- [HPSv2](https://github.com/tgxs002/HPSv2) and its OpenCLIP implementation are
  installed separately and retain their own notices.
- [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) uses the
  FLUX.1-dev non-commercial model license. Publishing this training code under
  MIT does not grant commercial rights to the model or trained derivatives.
- HPSv2.1, OpenCLIP weights and prompt datasets are separate assets and are not
  bundled. Their respective access and use terms apply.
- This directory uses native FLUX Euler steps, not the SD3 MixGRPO-derived
  solver in the sibling training release.
