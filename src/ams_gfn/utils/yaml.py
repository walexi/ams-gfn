"""Safe YAML configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from a file using PyYAML's safe loader.

    ``yaml.safe_load`` only constructs standard YAML scalar, sequence, and
    mapping values; it does not instantiate arbitrary Python objects. The
    helper also validates that the document root is a mapping, which matches
    the shape expected by project configuration files.

    Args:
        path: YAML file to load.

    Returns:
        The parsed YAML mapping. An empty YAML document returns an empty dict.

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a regular file.
        OSError: If the file cannot be opened or read.
        ValueError: If the YAML document is malformed.
        TypeError: If the YAML document root is not a mapping.
    """
    yaml_path = Path(path)
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YAML file does not exist: {yaml_path}")

    try:
        with yaml_path.open("r", encoding="utf-8") as stream:
            loaded = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {yaml_path}") from exc

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise TypeError(
            f"YAML document root must be a mapping, got {type(loaded).__name__}"
        )
    return loaded
