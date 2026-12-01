"""Concept-conditional co-activation of an anchor neuron with the neurons of an earlier layer.

For each concept cluster of the anchor (from a finished run) and each upstream neuron j, AUROC and MAD
compare j's features on the cluster's exemplars with 500 class-balanced ImageNet validation images;
upstream neurons are ranked by AUROC x MAD per concept.

python scripts/coactivation.py --run outputs/resnet18_layer4 --anchor 182 --target-layer layer3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism_v.config import CONTROL_SETS  # noqa: E402
from prism_v.data import iter_control_images  # noqa: E402
from prism_v.models import ActivationProbe  # noqa: E402
from prism_v.scoring import auroc, mad  # noqa: E402
from prism_v.steps.clustering import exemplar_image  # noqa: E402
from prism_v.utils import save_json  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="outputs/<run_name> of a finished run (steps 1-3)")
    p.add_argument("--anchor", type=int, required=True, help="anchor neuron id")
    p.add_argument("--target-layer", required=True, help="earlier layer, e.g. layer3")
    p.add_argument("--top", type=int, default=25, help="size of the per-concept top sets")
    args = p.parse_args()

    run = Path(args.run)
    step1 = yaml.safe_load((run / "1_sampling" / "config.yaml").read_text())
    clusters = {n["neuron_id"]: n for n in json.loads((run / "2_clustering" / "per_neuron_clusters.json").read_text())["neurons"]}
    labels = {n["neuron_id"]: n for n in json.loads((run / "3_labeling" / "per_neuron_labels.json").read_text())["neurons"]}
    anchor = clusters[args.anchor]
    concept_ids = np.asarray(anchor["cluster_labels"])
    images = [exemplar_image(run / "1_sampling", args.anchor, i) for i in anchor["kept_image_idxs"]]

    probe = ActivationProbe(step1["model"], args.target_layer, step1["aggregation"], step1["exclude_cls_token"])
    a1 = probe.activations_for(images, precropped=True)
    control = {**CONTROL_SETS["imagenet1k_val"], "n_control": 500, "balanced": True}
    a0 = probe.activations_for(list(iter_control_images(control)))

    k, n_up = anchor["k_effective"], a1.shape[1]
    score = np.array([[auroc(a0[:, j], a1[concept_ids == c, j]) * mad(a0[:, j], a1[concept_ids == c, j])
                       for c in range(k)] for j in range(n_up)])
    # rank 1 = highest AUROC x MAD for that concept
    ranks = np.argsort(np.argsort(-score, axis=0, kind="stable"), axis=0) + 1
    tops = [set(np.flatnonzero(ranks[:, c] <= args.top).tolist()) for c in range(k)]
    out = {
        "anchor": args.anchor, "target_layer": args.target_layer,
        "concepts": labels[args.anchor]["cluster_labels"],
        "top_sets": [sorted(t) for t in tops],
        "top_set_overlap": [[len(tops[a] & tops[b]) for b in range(k)] for a in range(k)],
        "chance_overlap": args.top ** 2 / n_up,
        "ranks": {str(j): ranks[j].tolist() for j in range(n_up)},
        "auroc_x_mad": {str(j): score[j].tolist() for j in range(n_up)},
    }
    out_path = run / f"coactivation_{args.anchor}_{args.target_layer}.json"
    save_json(out, out_path)
    print(f"Top-{args.top} overlaps per concept pair (chance {out['chance_overlap']:.1f}):")
    for row in out["top_set_overlap"]:
        print("  ", row)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
