"""Run PRISM-V end to end: python run.py --config configs/default.yaml [--steps 1-5]

1 sampling -> 2 clustering -> 3 labeling -> 4 scoring -> 5 polysemanticity + CSV export
"""
import argparse
import shutil
from pathlib import Path

import torch

from prism_v.config import load_config, step_configs
from prism_v.steps import clustering, labeling, polysemanticity, sampling, scoring
from prism_v.utils import save_yaml

STEP_DIRS = {1: "1_sampling", 2: "2_clustering", 3: "3_labeling", 4: "4_scoring", 5: "5_polysemanticity"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--steps", default="1-5", help="e.g. 1-5, 3-5 or 5 (earlier steps must exist)")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("PRISM-V needs a CUDA GPU, but none is visible.")

    cfg = load_config(args.config)
    first, _, last = args.steps.partition("-")
    steps = range(int(first), int(last or first) + 1)
    run_dir = Path(cfg["output_root"]) / cfg["run_name"]
    dirs = {s: run_dir / name for s, name in STEP_DIRS.items()}
    sc = step_configs(cfg)

    for s in steps:
        if dirs[s].exists():
            shutil.rmtree(dirs[s])
        if s == 1:
            sampling.run(sc["1"], dirs[1])
        elif s == 2:
            clustering.run(sc["2"], dirs[1], dirs[2])
        elif s == 3:
            labeling.run(sc["3"], dirs[1], dirs[2], dirs[3])
        elif s == 4:
            scoring.run(sc["4"], sc["1"], dirs[3], dirs[4])
        elif s == 5:
            polysemanticity.run(sc["5"], dirs[4], dirs[5])
            results = Path(cfg["results_root"]) / cfg["run_name"]
            polysemanticity.export(dirs[4], dirs[5], results,
                                   delta=cfg["polysemanticity"]["merge_threshold"],
                                   min_auroc=cfg["polysemanticity"]["min_auroc"])
            save_yaml(cfg, results / "config.yaml")


if __name__ == "__main__":
    main()
