import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


def setup_logging(log_file: str | Path | None = None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
        force=True,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def save_json(data, path: str | Path) -> None:
    Path(path).write_text(json.dumps(data, indent=2))


def save_yaml(data, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=110))
