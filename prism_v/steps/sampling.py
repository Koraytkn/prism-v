"""Step 1: percentile sampling of each neuron's exemplars from one pass over the probing stream."""
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

from prism_v.data import stream_loader, tensor_to_pil, vision_transform
from prism_v.models import HookManager, load_model, neuron_features
from prism_v.sampler import ExemplarBuffer, PercentileSampler, TopKSampler, best_effort_dedup
from prism_v.utils import device, save_json, save_yaml, set_seed, setup_logging


def run(cfg: dict, out_dir: Path) -> None:
    """cfg keys: model, layer, aggregation, exclude_cls_token, neurons | n_random, sampling, stream, seed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    save_yaml(cfg, out_dir / "config.yaml")
    set_seed(cfg["seed"])
    t0 = time.time()
    dev = device()
    layer, aggregation = cfg["layer"], cfg["aggregation"]
    sampling = cfg["sampling"]
    top_k = sampling["method"] == "top_k"

    loader = stream_loader(cfg["stream"], transform=vision_transform())
    model = load_model(cfg["model"], dev)
    if top_k:
        # k + 1 slots: the lowest one is dropped before clustering, as the P^2 minimum marker
        sampler = TopKSampler(sampling["top_k"] + 1)
    else:
        sampler = PercentileSampler(sampling["percentile_step"], sampling["start"], sampling["end"])
    batch_size = int(cfg["stream"]["batch_size"])
    buffer = ExemplarBuffer(init_batches=(sampler.m + batch_size - 1) // batch_size)
    neuron_ids = None
    global_idx = 0

    with HookManager(model, [layer]) as hooks, torch.no_grad():
        for batch_idx, (images, _) in enumerate(loader, start=1):
            b = images.shape[0]
            model(images.to(dev))
            feats = neuron_features(hooks.get(layer), aggregation, cfg["exclude_cls_token"])
            hooks.clear()
            if neuron_ids is None:
                neuron_ids = _resolve_neurons(cfg, int(feats.shape[1]))
                logging.info("Layer %s: %d neurons -> %s", layer, int(feats.shape[1]), neuron_ids)
            feats = feats[:, torch.as_tensor(neuron_ids, device=feats.device)]
            idx = torch.arange(global_idx, global_idx + b, dtype=torch.long).unsqueeze(1)
            sampler.partial_fit(idx, feats.cpu())

            kept = [] if sampler.candidate_inputs is None else sampler.candidate_inputs[:, :, 0].flatten().tolist()
            buffer.update(kept, global_idx, images)
            global_idx += b
            if batch_idx == 1 or batch_idx % 100 == 0:
                logging.info("%d images, %.1f images/s", global_idx, global_idx / max(time.time() - t0, 1e-9))

    logging.info("Stream finished: %d images", global_idx)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    layer_dir = out_dir / "neurons"
    summary = []
    for local, nid in enumerate(neuron_ids):
        inputs = sampler.candidate_inputs[local]
        acts = sampler.candidate_activation[local]
        if not top_k:
            inputs, acts = best_effort_dedup(inputs, acts, sampler.q[local])
        ndir = layer_dir / str(nid)
        (ndir / "images").mkdir(parents=True, exist_ok=True)
        np.save(ndir / "image_indices.npy", inputs.numpy())
        np.save(ndir / "activation_values.npy", acts.numpy())
        unique = sorted(set(inputs[:, 0].tolist()))
        for i in unique:
            if i in buffer.images:
                tensor_to_pil(buffer.images[i]).save(ndir / "images" / f"{i}.png")
        summary.append({"neuron_id": int(nid), "unique_images": len(unique)})

    save_json({"layer": layer, "neurons": summary, "images_streamed": global_idx}, out_dir / "summary.json")
    logging.info("Step 1 done in %.0fs: mean %.1f distinct exemplars per neuron", time.time() - t0,
                 np.mean([s["unique_images"] for s in summary]))


def _resolve_neurons(cfg: dict, n_units: int) -> list[int]:
    if cfg.get("neurons"):
        ids = sorted(int(i) for i in cfg["neurons"])
        if ids[-1] >= n_units or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid neuron ids for a layer with {n_units} neurons: {ids}")
        return ids
    if cfg.get("n_random"):
        return sorted(random.Random(cfg["seed"]).sample(range(n_units), int(cfg["n_random"])))
    return list(range(n_units))
