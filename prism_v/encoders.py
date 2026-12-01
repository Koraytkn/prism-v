import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from prism_v.data import stream_loader


def clip_features(out, kind: str, dim: int, projection) -> torch.Tensor:
    """Projected CLIP embedding; transformers versions return a tensor or an output object."""
    if torch.is_tensor(out):
        return out
    embeds = getattr(out, f"{kind}_embeds", None)
    if embeds is not None and embeds.shape[-1] == dim:
        return embeds
    pooled = out.pooler_output
    if kind == "image" and pooled.shape[-1] == dim:
        return pooled
    return projection(pooled)


class ImageEncoder:
    """DINOv2 / DINOv3 (CLS after the final layer norm) or OpenCLIP ViT-L/14 (image embedding)."""

    def __init__(self, name: str, hf_repo: str, hf_revision: str, output_dim: int, device: str):
        self.name, self.hf_repo, self.hf_revision = name, hf_repo, hf_revision
        self.output_dim, self.device = output_dim, device
        self._model = self._processor = None

    def _load(self) -> None:
        logging.info("Loading %s @ %s", self.hf_repo, self.hf_revision[:12])
        if self.name == "openclip_vitl14":
            from transformers import CLIPImageProcessor, CLIPModel
            self._processor = CLIPImageProcessor.from_pretrained(self.hf_repo, revision=self.hf_revision)
            model = CLIPModel.from_pretrained(self.hf_repo, revision=self.hf_revision)
        else:
            from transformers import AutoImageProcessor, AutoModel
            self._processor = AutoImageProcessor.from_pretrained(self.hf_repo, revision=self.hf_revision)
            model = AutoModel.from_pretrained(self.hf_repo, revision=self.hf_revision)
        self._model = model.to(self.device).eval()

    @torch.no_grad()
    def encode(self, images: list[Image.Image]) -> np.ndarray:
        if self._model is None:
            self._load()
        pixels = self._processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        cuda = torch.device(self.device).type == "cuda"
        with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.float16, enabled=cuda):
            if self.name == "openclip_vitl14":
                out = self._model.get_image_features(pixel_values=pixels)
                feats = clip_features(out, "image", self.output_dim, self._model.visual_projection)
            else:
                feats = self._model(pixel_values=pixels).pooler_output
        return feats.float().cpu().numpy()


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


class Centering:
    """l2-normalize, subtract the mean normalized embedding of natural images, l2-normalize again."""

    def __init__(self, mean_vec: np.ndarray):
        self.mean_vec = mean_vec.astype(np.float32)

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return _l2(_l2(raw.astype(np.float32)) - self.mean_vec).astype(np.float32)

    @classmethod
    def fit_or_load(cls, encoder: ImageEncoder, stream_cfg: dict, n_images: int, cache_dir: Path) -> "Centering":
        """Mean over the first `n_images` images of the shuffled probing stream; cached per encoder revision."""
        path = Path(cache_dir) / f"{encoder.name}_{encoder.hf_revision[:12]}_{n_images}.npy"
        if path.is_file():
            logging.info("Centering mean loaded from %s", path)
            return cls(np.load(path))
        logging.info("Fitting the centering mean on %d probing images", n_images)
        embs, n = [], 0
        for pils, _ in stream_loader(stream_cfg):
            pils = pils[: n_images - n]
            embs.append(encoder.encode(pils))
            n += len(pils)
            if n >= n_images:
                break
        raw = np.concatenate(embs, axis=0)
        if raw.shape[0] < n_images:
            raise RuntimeError(f"Stream yielded {raw.shape[0]} of {n_images} images for the centering mean.")
        mean_vec = _l2(raw.astype(np.float32)).mean(axis=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, mean_vec)
        return cls(mean_vec)
