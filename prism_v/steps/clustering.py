"""Step 2: cluster each neuron's exemplars in the centered embedding space of a self-supervised encoder."""
import json
import logging
import time
from pathlib import Path

import numpy as np
from PIL import Image

from prism_v.clustering import ClusteringSkipped, clean_exemplars, kmeans
from prism_v.encoders import Centering, ImageEncoder
from prism_v.utils import device, save_json, save_yaml, setup_logging


def exemplar_image(step1_dir: Path, neuron_id: int, image_idx: int) -> Image.Image:
    return Image.open(Path(step1_dir) / "neurons" / str(neuron_id) / "images" / f"{image_idx}.png").convert("RGB")


def run(cfg: dict, step1_dir: Path, out_dir: Path) -> None:
    """cfg keys: encoder, k, centering_images, centering_cache, stream, seed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    save_yaml(cfg, out_dir / "config.yaml")
    t0 = time.time()

    encoder = ImageEncoder(**cfg["encoder"], device=device())
    centering = Centering.fit_or_load(encoder, cfg["stream"], cfg["centering_images"], Path(cfg["centering_cache"]))

    step1 = json.loads((step1_dir / "summary.json").read_text())
    kept: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n in step1["neurons"]:
        nid = n["neuron_id"]
        ndir = step1_dir / "neurons" / str(nid)
        idxs, acts = clean_exemplars(np.load(ndir / "image_indices.npy"), np.load(ndir / "activation_values.npy"))
        on_disk = np.array([(ndir / "images" / f"{i}.png").is_file() for i in idxs], dtype=bool)
        if not on_disk.all():
            logging.warning("Neuron %d: %d exemplar images missing, skipped", nid, int((~on_disk).sum()))
        kept[nid] = (idxs[on_disk], acts[on_disk])

    # encode every distinct image once, in sorted order and batches of 64
    owner = {}
    for nid, (idxs, _) in kept.items():
        for i in idxs.tolist():
            owner.setdefault(int(i), nid)
    order = sorted(owner)
    raw = {}
    for s in range(0, len(order), 64):
        batch = order[s:s + 64]
        for i, e in zip(batch, encoder.encode([exemplar_image(step1_dir, owner[i], i) for i in batch])):
            raw[i] = e.astype(np.float32)
    logging.info("Encoded %d distinct exemplars", len(order))

    results, skipped, arrays = [], [], {}
    for nid, (idxs, acts) in kept.items():
        emb = centering.transform(np.stack([raw[int(i)] for i in idxs]))
        try:
            cl = kmeans(emb, cfg["k"], seed=cfg["seed"])
        except ClusteringSkipped as e:
            logging.warning("Neuron %d skipped: %s", nid, e)
            skipped.append({"neuron_id": nid, "reason": str(e)})
            continue
        arrays[f"{nid}__embeddings"] = emb
        arrays[f"{nid}__centroids"] = cl["centroids"]
        arrays[f"{nid}__labels"] = cl["labels"]
        arrays[f"{nid}__image_idxs"] = idxs.astype(np.int64)
        results.append({
            "layer": step1["layer"],
            "neuron_id": nid,
            "n_exemplars": int(len(idxs)),
            "kept_image_idxs": idxs.tolist(),
            "kept_activations": acts.tolist(),
            "k_effective": cl["k_effective"],
            "cluster_labels": cl["labels"].tolist(),
            "cluster_sizes": cl["cluster_sizes"],
            "silhouette": cl["silhouette"],
        })

    save_json({"encoder": cfg["encoder"], "neurons": results, "skipped": skipped}, out_dir / "per_neuron_clusters.json")
    np.savez_compressed(out_dir / "cluster_embeddings.npz", **arrays)
    logging.info("Step 2 done in %.0fs: %d neurons clustered, %d skipped", time.time() - t0, len(results), len(skipped))
