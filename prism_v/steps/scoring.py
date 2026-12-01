"""Step 4: score each description by synthesized-image activations vs. natural control images (AUROC, MAD)."""
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from prism_v.data import iter_control_images
from prism_v.generators import ImageGenerator
from prism_v.models import ActivationProbe
from prism_v.scoring import auroc, mad
from prism_v.utils import device, save_json, save_yaml, setup_logging

# images are rendered from "A realistic photo of {description}"; the template id enters the image seeds
PROMPT_TEMPLATE = {"id": "cosy_realistic_photo_v1", "template": "A realistic photo of {label}"}


def _neuron_seed(base_seed: int, neuron_id: int) -> int:
    canonical = json.dumps(PROMPT_TEMPLATE, sort_keys=True, ensure_ascii=False)
    template_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return (base_seed * 1_000_003 + neuron_id * 1_009 + int(template_hash[:6], 16)) % (2**31 - 1)


def run(cfg: dict, step1_cfg: dict, step3_dir: Path, out_dir: Path) -> None:
    """cfg keys: generator, images_per_description, control, seed, save_images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    save_yaml(cfg, out_dir / "config.yaml")
    t0 = time.time()
    dev = device()

    neurons = json.loads((step3_dir / "per_neuron_labels.json").read_text())["neurons"]
    ids = [n["neuron_id"] for n in neurons]
    probe = ActivationProbe(step1_cfg["model"], step1_cfg["layer"], step1_cfg["aggregation"],
                            step1_cfg["exclude_cls_token"], device=dev)

    # control activations A_0, forwarded in chunks
    chunks, chunk = [], []
    for img in iter_control_images(cfg["control"]):
        chunk.append(img)
        if len(chunk) == 1024:
            chunks.append(probe.activations_for(chunk, ids))
            chunk = []
    if chunk:
        chunks.append(probe.activations_for(chunk, ids))
    a0_all = np.concatenate(chunks, axis=0)
    np.savez_compressed(out_dir / "control_activations.npz", a0=a0_all, neuron_ids=np.asarray(ids))
    logging.info("Control activations: %s", a0_all.shape)

    generator = ImageGenerator(**cfg["generator"], device=dev)
    m = cfg["images_per_description"]
    results = []
    for col, neuron in enumerate(neurons):
        nid = neuron["neuron_id"]
        kept = [(c, lbl.strip()) for c, lbl in enumerate(neuron["cluster_labels"]) if lbl and lbl.strip()]
        prompts = [PROMPT_TEMPLATE["template"].format(label=lbl) for _, lbl in kept]
        images, seeds = generator.generate(prompts, m, _neuron_seed(cfg["seed"], nid))
        if cfg.get("save_images", True):
            for i, img in enumerate(images):
                c = kept[i // m][0]
                d = out_dir / "synthetic_images" / str(nid) / f"cluster_{c}"
                d.mkdir(parents=True, exist_ok=True)
                img.save(d / f"img_{i % m:02d}_seed{seeds[i]}.png")
        a1 = probe.activations_for(images, [nid])[:, 0].reshape(len(prompts), m)
        a0 = a0_all[:, col]
        per_cluster = [{
            "cluster_id": c, "label": neuron["cluster_labels"][c], "prompt_fed_to_generator": prompts[k],
            "auc": auroc(a0, a1[k]), "mad": mad(a0, a1[k]), "a1_mean": float(a1[k].mean()),
        } for k, (c, _) in enumerate(kept)]
        results.append({"layer": neuron["layer"], "neuron_id": nid, "k_labels": len(kept), "per_cluster": per_cluster})
        logging.info("Neuron %d (%d/%d): AUROC %s", nid, col + 1, len(neurons),
                     [round(p["auc"], 3) for p in per_cluster])

    save_json({"generator": cfg["generator"], "control": cfg["control"]["name"], "n_control": int(a0_all.shape[0]),
               "images_per_description": m, "neurons": results}, out_dir / "per_neuron_description_scores.json")
    logging.info("Step 4 done in %.0fs", time.time() - t0)
