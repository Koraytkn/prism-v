import hashlib
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image

from prism_v.data import vision_transform

_CONSTRUCTORS = {"resnet18": torchvision.models.resnet18, "resnet50": torchvision.models.resnet50,
                 "vit_b_16": torchvision.models.vit_b_16}
_WEIGHTS = {"resnet18": torchvision.models.ResNet18_Weights, "resnet50": torchvision.models.ResNet50_Weights,
            "vit_b_16": torchvision.models.ViT_B_16_Weights}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_checkpoint(constructor, ckpt: dict) -> nn.Module:
    # external checkpoint (Places365 ResNet50), verified by sha256
    dst = Path(torch.hub.get_dir()) / "checkpoints" / ckpt["url"].rsplit("/", 1)[-1]
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(ckpt["url"], str(dst), hash_prefix=ckpt["sha256"])
    if _sha256(dst) != ckpt["sha256"]:
        raise ValueError(f"sha256 mismatch for {dst}; delete it to re-download.")
    state = torch.load(dst, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.removeprefix(ckpt.get("strip_prefix", "")): v for k, v in state.items()}
    model = constructor(num_classes=int(ckpt["num_classes"]))
    model.load_state_dict(state, strict=True)
    return model


def load_model(model_cfg: dict, device: str) -> nn.Module:
    constructor = _CONSTRUCTORS[model_cfg["name"]]
    if model_cfg.get("checkpoint"):
        model = _load_checkpoint(constructor, model_cfg["checkpoint"])
    else:
        model = constructor(weights=getattr(_WEIGHTS[model_cfg["name"]], model_cfg["weights"]))
    if model_cfg.get("joint"):
        from prism_v.joint import JointPairModel
        model = JointPairModel(model, model_cfg["joint"])
    return model.eval().to(device)


class HookManager:
    """Captures the output of the named modules during a forward pass."""

    def __init__(self, model: nn.Module, layer_names: list[str]):
        self.model, self.layer_names = model, layer_names
        self.activations: dict[str, torch.Tensor] = {}
        self._handles = []

    def __enter__(self) -> "HookManager":
        modules = dict(self.model.named_modules())
        for name in self.layer_names:
            if name not in modules:
                raise ValueError(f"Module {name} not found.")

            def hook(m, i, o, name=name):
                self.activations[name] = o.detach()
            self._handles.append(modules[name].register_forward_hook(hook))
        return self

    def __exit__(self, *args):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def get(self, name: str) -> torch.Tensor:
        return self.activations[name]

    def clear(self):
        self.activations.clear()


def channel_map(act: torch.Tensor, exclude_cls_token: bool) -> torch.Tensor:
    """[B, C, H, W] maps stay as they are; ViT tokens [B, T, D] become [B, D, T] (CLS dropped if requested)."""
    if act.ndim == 4:
        return act
    if act.ndim == 3:
        tokens = act[:, 1:, :] if exclude_cls_token else act
        return tokens.permute(0, 2, 1).contiguous()
    raise ValueError(f"Unsupported activation shape {tuple(act.shape)}")


def aggregate(name: str, m: torch.Tensor) -> torch.Tensor:
    """Reduce a channel map to one scalar per neuron: gap | gmp | cls."""
    dims = (-2, -1) if m.ndim == 4 else -1
    if name == "gap":
        return torch.mean(m, dim=dims)
    if name == "gmp":
        return torch.amax(m, dim=dims)
    if name == "cls":
        return m[:, :, 0]
    raise ValueError(f"Unknown aggregation {name!r}")


def neuron_features(model_out: torch.Tensor, aggregation: str, exclude_cls_token: bool) -> torch.Tensor:
    return aggregate(aggregation, channel_map(model_out, exclude_cls_token))


class ActivationProbe:
    """Features f_{l,i}(x) of a subject-model layer for PIL images."""

    def __init__(self, model_cfg: dict, layer: str, aggregation: str, exclude_cls_token: bool,
                 device: Optional[str] = None):
        self.model_cfg, self.layer = model_cfg, layer
        self.aggregation, self.exclude_cls_token = aggregation, exclude_cls_token
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._transform = vision_transform()
        self._precropped = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(), vision_transform().transforms[-1]])

    @torch.no_grad()
    def activations_for(self, images: list[Image.Image], neuron_ids: Optional[list[int]] = None,
                        batch_size: int = 64, precropped: bool = False) -> np.ndarray:
        """(n_images, n_neurons) features; `precropped` skips resize/crop for 224x224 exemplars."""
        if self._model is None:
            self._model = load_model(self.model_cfg, self.device)
        transform = self._precropped if precropped else self._transform
        out = []
        for start in range(0, len(images), batch_size):
            x = torch.stack([transform(img.convert("RGB")) for img in images[start:start + batch_size]])
            with HookManager(self._model, [self.layer]) as hm:
                self._model(x.to(self.device))
                f = neuron_features(hm.get(self.layer), self.aggregation, self.exclude_cls_token)
            if neuron_ids:
                f = f[:, torch.as_tensor(neuron_ids, device=f.device)]
            out.append(f.float().cpu().numpy())
        if not out:
            return np.zeros((0, len(neuron_ids or [])), dtype=np.float32)
        return np.concatenate(out, axis=0)
