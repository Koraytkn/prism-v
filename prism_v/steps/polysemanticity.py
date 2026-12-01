"""Step 5: polysemanticity of each neuron's descriptions, then the CSV export of all results."""
import csv
import json
import logging
from pathlib import Path

import numpy as np

from prism_v.polysemanticity import TextEncoder, merge_groups, polysemanticity_score, similarity_matrix
from prism_v.utils import device, save_json, save_yaml, setup_logging


def run(cfg: dict, step4_dir: Path, out_dir: Path) -> None:
    """cfg keys: text_encoder. Embeds every non-empty description and stores per-neuron similarity matrices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    save_yaml(cfg, out_dir / "config.yaml")
    scores = json.loads((step4_dir / "per_neuron_description_scores.json").read_text())["neurons"]
    labels = [[p["label"] for p in n["per_cluster"]] for n in scores]
    emb = TextEncoder(**cfg["text_encoder"], device=device()).encode([lbl for ls in labels for lbl in ls])
    out, start = [], 0
    for n, ls in zip(scores, labels):
        S = similarity_matrix(emb[start:start + len(ls)])
        start += len(ls)
        out.append({"neuron_id": n["neuron_id"], "labels": ls, "similarity_matrix": S.tolist(),
                    "polysemanticity_score": polysemanticity_score(S)})
    save_json({"neurons": out}, out_dir / "per_neuron_polysemy.json")
    logging.info("Step 5 done: %d neurons", len(out))


def export(step4_dir: Path, step5_dir: Path, results_dir: Path,
           delta: float = 0.60, min_auroc: float = 0.5) -> None:
    """Write descriptions.csv (one row per description), neurons.csv (one row per neuron) and summary.csv."""
    results_dir.mkdir(parents=True, exist_ok=True)
    poly = {n["neuron_id"]: n for n in json.loads((step5_dir / "per_neuron_polysemy.json").read_text())["neurons"]}
    scores = json.loads((step4_dir / "per_neuron_description_scores.json").read_text())["neurons"]

    desc_rows, neuron_rows = [], []
    for n in scores:
        nid, pcs = n["neuron_id"], n["per_cluster"]
        if not pcs:
            continue
        S = np.asarray(poly[nid]["similarity_matrix"], float)
        assert [p["label"] for p in pcs] == poly[nid]["labels"]
        auc = np.array([p["auc"] for p in pcs], float)
        mads = np.array([p["mad"] for p in pcs], float)
        groups = merge_groups(S, range(len(pcs)), delta)
        supported = np.flatnonzero(auc > min_auroc)
        group_of = {i: g for g, members in enumerate(groups) for i in members}
        for i, p in enumerate(pcs):
            desc_rows.append({
                "layer": n["layer"], "neuron": nid, "cluster": p["cluster_id"], "description": p["label"],
                "auroc": p["auc"], "mad": p["mad"], "concept_group": group_of[i], "supported": bool(auc[i] > min_auroc),
            })
        best = int(np.argmax(auc))
        neuron_rows.append({
            "layer": n["layer"], "neuron": nid, "best_description": pcs[best]["label"],
            "best_auroc": auc[best], "best_mad": mads[best], "mean_auroc": auc.mean(), "mean_mad": mads.mean(),
            "polysemanticity_score": polysemanticity_score(S),
            "concepts": len(groups),
            "verified_concepts": len(merge_groups(S, supported, delta)) if supported.size else 0,
        })

    _write_csv(results_dir / "descriptions.csv", desc_rows)
    _write_csv(results_dir / "neurons.csv", neuron_rows)
    summary = []
    for col in ("best_auroc", "best_mad", "mean_auroc", "mean_mad", "polysemanticity_score",
                "concepts", "verified_concepts"):
        v = np.array([r[col] for r in neuron_rows], float)
        idx = np.random.default_rng(0).integers(0, len(v), (10_000, len(v)))
        lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
        summary.append({"metric": col, "mean": v.mean(), "ci95_low": lo, "ci95_high": hi, "median": np.median(v)})
    _write_csv(results_dir / "summary.csv", summary)
    for s in summary:
        logging.info("%-22s mean %.3f [%.3f, %.3f]  median %.3f", s["metric"], s["mean"],
                     s["ci95_low"], s["ci95_high"], s["median"])


def _write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
