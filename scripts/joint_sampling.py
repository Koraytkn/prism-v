"""Joint sampling: percentile sampling, clustering and labeling on J = min(F_a(f_a), F_j(f_j)).

F is the empirical CDF of each neuron on a fixed reference sample of 50k ImageNet-21k images.
Each pair becomes one channel of a virtual layer `joint`; steps 1-3 then run as usual.

python scripts/joint_sampling.py --config configs/default.yaml --pairs layer3:65,layer4:182 layer3:96,layer4:95
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prism_v.config import PROBING_STREAM, load_config, step_configs  # noqa: E402
from prism_v.joint import build_reference  # noqa: E402
from prism_v.steps import clustering, labeling, sampling  # noqa: E402
from prism_v.utils import device  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml", help="run config (subject model and settings)")
    p.add_argument("--pairs", nargs="+", required=True, help="pairs as <layer>:<id>,<layer>:<id>")
    p.add_argument("--name", default=None, help="run name (default: <run_name>_joint)")
    p.add_argument("--reference-images", type=int, default=50_000)
    args = p.parse_args()

    cfg = load_config(args.config)
    pairs = [pair.split(",") for pair in args.pairs]
    run_dir = Path(cfg["output_root"]) / (args.name or f"{cfg['run_name']}_joint")
    reference = run_dir / "reference.npz"
    sc = step_configs(cfg)

    if not reference.is_file():
        # a separately seeded stream, so the reference images differ from the sampling order
        stream = {**PROBING_STREAM, "seed": 2026, "take_n": args.reference_images}
        build_reference(sc["1"]["model"], [u for pair in pairs for u in pair], cfg["aggregation"], stream,
                        reference, device())

    step1 = dict(sc["1"])
    step1["model"] = {**step1["model"], "joint": {"pairs": pairs, "aggregation": cfg["aggregation"],
                                                  "reference_path": str(reference)}}
    step1.update(layer="joint", aggregation="gap", exclude_cls_token=False,
                 neurons=list(range(len(pairs))), n_random=None)
    sampling.run(step1, run_dir / "1_sampling")
    clustering.run(sc["2"], run_dir / "1_sampling", run_dir / "2_clustering")
    labeling.run(sc["3"], run_dir / "1_sampling", run_dir / "2_clustering", run_dir / "3_labeling")
    for i, pair in enumerate(pairs):
        print(f"joint neuron {i} = {pair[0]} x {pair[1]}")
    print(f"Labels: {run_dir / '3_labeling' / 'per_neuron_labels.json'}")


if __name__ == "__main__":
    main()
