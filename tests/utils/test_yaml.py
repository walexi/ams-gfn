"""Tests for safe YAML configuration loading."""

from pathlib import Path

import pytest

from ams_gfn.utils.yaml import load_yaml


def test_load_yaml_returns_mapping(tmp_path: Path) -> None:
    """Load scalar and nested mapping values from a YAML file."""
    path = tmp_path / "config.yaml"
    path.write_text("batch_size: 32\nmodel:\n  hidden_dim: 128\n", encoding="utf-8")

    assert load_yaml(path) == {
        "batch_size": 32,
        "model": {"hidden_dim": 128},
    }


def test_load_yaml_returns_empty_mapping_for_empty_file(tmp_path: Path) -> None:
    """Treat an empty YAML document as an empty configuration mapping."""
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")

    assert load_yaml(path) == {}


def test_load_yaml_rejects_missing_file(tmp_path: Path) -> None:
    """Raise FileNotFoundError when the YAML file is absent."""
    with pytest.raises(FileNotFoundError):
        load_yaml(tmp_path / "missing.yaml")


def test_load_yaml_rejects_malformed_yaml(tmp_path: Path) -> None:
    """Raise ValueError for malformed YAML syntax."""
    path = tmp_path / "invalid.yaml"
    path.write_text("key: [unclosed", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid YAML"):
        load_yaml(path)


@pytest.mark.parametrize("contents", ["- item\n", "a scalar\n"])
def test_load_yaml_requires_mapping_root(
    tmp_path: Path,
    contents: str,
) -> None:
    """Reject YAML documents whose root is not a mapping."""
    path = tmp_path / "non_mapping.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(TypeError, match="root must be a mapping"):
        load_yaml(path)


def test_load_yaml_does_not_construct_python_objects(tmp_path: Path) -> None:
    """Reject Python object tags instead of constructing arbitrary objects."""
    path = tmp_path / "unsafe.yaml"
    path.write_text(
        "object: !!python/object/apply:os.system ['echo unsafe']\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid YAML"):
        load_yaml(path)
