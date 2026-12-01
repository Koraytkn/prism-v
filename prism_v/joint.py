"""Joint sampling of two neurons: J(x) = min(F_a(f_a(x)), F_j(f_j(x))) with F the empirical CDF on a reference sample."""
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from prism_v.data import stream_loader, vision_transform
from prism_v.models import HookManager, load_model, neuron_features

# above the reference maximum, scores keep increasing by a small z-score slope
TAIL_Z_SLOPE = 1e-3


def parse_unit(spec: str) -> tuple[str, int]:
    layer, _, neuron = str(spec).rpartition(":")
    return layer, int(neuron)


def rank_normalize(acts: torch.Tensor, ref_sorted: torch.Tensor, ref_std: torch.Tensor) -> torch.Tensor:
    """Continuous empirical CDF of acts over the sorted reference activations."""
    acts = acts.contiguous()
    n = ref_sorted.numel()
    i = torch.searchsorted(ref_sorted, acts, right=True)
    lo = ref_sorted[(i - 1).clamp(min=0)]
    hi = ref_sorted[i.clamp(max=n - 1)]
    inside = (i > 0) & (i < n)
    frac = torch.where(inside, (acts - lo) / (hi - lo).clamp(min=torch.finfo(acts.dtype).tiny), torch.zeros_like(acts))
    v = ((i - n).to(acts.dtype) + frac) / n
    v = torch.where(i >= n, TAIL_Z_SLOPE * (acts - ref_sorted[-1]) / ref_std, v)
    return torch.where(i == 0, torch.full_like(v, -1.0), v)


def build_reference(model_cfg: dict, units: list[str], aggregation: str, stream_cfg: dict,
                    out_path: Path, device: str) -> None:
    """Sorted activations of the units on the reference stream (50k images in the paper)."""
    units = sorted({parse_unit(u) for u in units})
    layers = sorted({u[0] for u in units})
    model = load_model(model_cfg, device)
    acts = {u: [] for u in units}
    with HookManager(model, layers) as hooks, torch.no_grad():
        for images, _ in stream_loader(stream_cfg, transform=vision_transform()):
            model(images.to(device))
            for layer in layers:
                f = neuron_features(hooks.get(layer), aggregation, False)
                for u in units:
                    if u[0] == layer:
                        acts[u].append(f[:, u[1]].float().cpu().numpy())
            hooks.clear()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"{l}__{i}": np.sort(np.concatenate(v)).astype(np.float32) for (l, i), v in acts.items()}
    np.savez_compressed(out_path, **arrays)
    std = {k: float(np.std(v, ddof=1)) for k, v in arrays.items()}
    out_path.with_suffix(".json").write_text(json.dumps({"aggregation": aggregation, "std": std}, indent=2))
    logging.info("Joint reference: %d images -> %s", len(next(iter(arrays.values()))), out_path)


class JointPairModel(nn.Module):
    """Wraps a model; the virtual layer `joint` outputs one channel J per [unit_a, unit_b] pair."""

    def __init__(self, base: nn.Module, joint_cfg: dict) -> None:
        super().__init__()
        self.base = base
        self.pairs = [(parse_unit(a), parse_unit(b)) for a, b in joint_cfg["pairs"]]
        self.aggregation = joint_cfg["aggregation"]
        ref_path = Path(joint_cfg["reference_path"])
        meta = json.loads(ref_path.with_suffix(".json").read_text())
        with np.load(ref_path) as z:
            self._ref = {k: torch.as_tensor(z[k]) for k in z.files}
        self._std = {k: torch.tensor(v) for k, v in meta["std"].items()}
        self.joint = nn.Identity()
        self._scalars: dict[str, torch.Tensor] = {}
        modules = dict(self.base.named_modules())
        for layer in sorted({u[0] for pair in self.pairs for u in pair}):
            modules[layer].register_forward_hook(self._hook(layer))

    def _hook(self, layer: str):
        def hook(module, inputs, output):
            self._scalars[layer] = neuron_features(output, self.aggregation, False)
        return hook

    def _cdf(self, u: tuple[str, int]) -> torch.Tensor:
        key = f"{u[0]}__{u[1]}"
        acts = self._scalars[u[0]][:, u[1]].float()
        return rank_normalize(acts, self._ref[key].to(acts.device), self._std[key].to(acts.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._scalars = {}
        out = self.base(x)
        scores = torch.stack([torch.minimum(self._cdf(a), self._cdf(b)) for a, b in self.pairs], dim=1)
        self.joint(scores[:, :, None, None])
        return out
