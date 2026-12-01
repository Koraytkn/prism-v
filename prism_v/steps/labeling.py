"""Step 3: describe each concept cluster with a vision-language model."""
import json
import logging
import time
from pathlib import Path

import numpy as np

from prism_v.clustering import centroid_closest
from prism_v.labeler import QwenLabeler
from prism_v.steps.clustering import exemplar_image
from prism_v.utils import device, save_json, save_yaml, setup_logging


def run(cfg: dict, step1_dir: Path, step2_dir: Path, out_dir: Path) -> None:
    """cfg keys: vlm, prompt (system, user_template, max_new_tokens, max_words), images_per_cluster."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    save_yaml(cfg, out_dir / "config.yaml")
    t0 = time.time()

    prompt = cfg["prompt"]
    labeler = QwenLabeler(**cfg["vlm"], max_new_tokens=prompt["max_new_tokens"],
                          max_words=prompt["max_words"], device=device())
    clusters = json.loads((step2_dir / "per_neuron_clusters.json").read_text())
    npz = np.load(step2_dir / "cluster_embeddings.npz")

    results = []
    for i, neuron in enumerate(clusters["neurons"], 1):
        nid = neuron["neuron_id"]
        idxs = npz[f"{nid}__image_idxs"]
        selected = centroid_closest(npz[f"{nid}__embeddings"], npz[f"{nid}__labels"],
                                    npz[f"{nid}__centroids"], cfg["images_per_cluster"])
        labels, raws, picked = [], [], []
        for c in range(neuron["k_effective"]):
            members = [int(idxs[row]) for row, _ in selected.get(c, [])]
            images = [exemplar_image(step1_dir, nid, m) for m in members]
            label, raw = labeler.label(images, prompt["system"], prompt["user_template"]) if images else ("", "")
            labels.append(label)
            raws.append(raw)
            picked.append(members)
        results.append({"layer": neuron["layer"], "neuron_id": nid, "k_effective": neuron["k_effective"],
                        "cluster_labels": labels, "selected_image_idxs": picked, "raw_responses": raws})
        logging.info("Neuron %d (%d/%d): %s", nid, i, len(clusters["neurons"]), labels)

    save_json({"vlm": cfg["vlm"], "prompt": prompt, "neurons": results}, out_dir / "per_neuron_labels.json")
    logging.info("Step 3 done in %.0fs", time.time() - t0)
