"""Configuration loading for the CLV project.

config/config.yaml is the SINGLE source of truth. load_config() parses and
caches it. A global seed is defined (the pipeline is deterministic; BG/NBD
optimization is deterministic given a fixed start, but the seed is recorded).
"""
from __future__ import annotations

import os
from functools import lru_cache

import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG_PATH = os.path.join(REPO_ROOT, "config", "config.yaml")


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    path = path or CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = path
    return cfg


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds where randomness exists."""
    import random

    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # noqa: F401
        torch.manual_seed(seed)
    except Exception:
        pass
