import logging

import torch
from PIL import Image


class ImageGenerator:
    """Stable Diffusion 3.5 Large or SDXL base 1.0; image j of prompt p gets seed base * 1000003 + p * 1009 + j."""

    def __init__(self, name: str, hf_repo: str, hf_revision: str, steps: int, guidance_scale: float,
                 dtype: str, batch_size: int, device: str, image_size: int = 1024):
        self.name, self.hf_repo, self.hf_revision = name, hf_repo, hf_revision
        self.steps, self.guidance_scale, self.batch_size = steps, guidance_scale, batch_size
        self.dtype = getattr(torch, dtype)
        self.device, self.image_size = device, image_size
        self._pipe = None

    def _load(self) -> None:
        logging.info("Loading %s @ %s", self.hf_repo, self.hf_revision[:12])
        if self.name == "sdxl_base":
            from diffusers import StableDiffusionXLPipeline
            pipe = StableDiffusionXLPipeline.from_pretrained(
                self.hf_repo, revision=self.hf_revision, torch_dtype=self.dtype, variant="fp16",
                use_safetensors=True, add_watermarker=False)
        else:
            from diffusers import StableDiffusion3Pipeline
            pipe = StableDiffusion3Pipeline.from_pretrained(self.hf_repo, revision=self.hf_revision,
                                                            torch_dtype=self.dtype)
        pipe.set_progress_bar_config(disable=True)
        self._pipe = pipe.to(self.device)

    def generate(self, prompts: list[str], m: int, base_seed: int) -> tuple[list[Image.Image], list[int]]:
        if self._pipe is None:
            self._load()
        jobs = [(p, j, prompt) for p, prompt in enumerate(prompts) for j in range(m)]
        images, seeds = [], []
        for s in range(0, len(jobs), self.batch_size):
            chunk = jobs[s:s + self.batch_size]
            chunk_seeds = [base_seed * 1_000_003 + p * 1_009 + j for p, j, _ in chunk]
            out = self._pipe(
                prompt=[c[2] for c in chunk],
                num_inference_steps=self.steps,
                guidance_scale=self.guidance_scale,
                generator=[torch.Generator(device=self.device).manual_seed(x) for x in chunk_seeds],
                height=self.image_size,
                width=self.image_size,
            )
            images.extend(out.images)
            seeds.extend(chunk_seeds)
        return images, seeds
