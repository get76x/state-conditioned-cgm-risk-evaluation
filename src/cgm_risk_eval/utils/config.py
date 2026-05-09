"""YAML config loading with environment-variable overrides and deep merge."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML config file into a plain ``dict``.

    Raises ``FileNotFoundError`` if the path does not exist and ``ValueError``
    if the file does not parse to a mapping at the top level.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"Top-level YAML in {p} must be a mapping, got {type(data).__name__}")
    return dict(data)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base``.

    Lists and scalars are replaced; mappings are merged. ``base`` is not mutated.
    """
    out: dict[str, Any] = deepcopy(dict(base))
    for k, v in override.items():
        if k in out and isinstance(out[k], Mapping) and isinstance(v, Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out
