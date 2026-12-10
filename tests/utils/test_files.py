"""Tests for atomic file-writing helpers."""

import pickle
from pathlib import Path

import pytest

from ams_gfn.utils.files import atomic_save


def test_atomic_save_writes_and_replaces_file(tmp_path: Path) -> None:
    """Save readable data and leave no temporary files behind."""
    destination = tmp_path / "sample.pkl"
    atomic_save({"value": 3}, pickle.dump, destination)

    with destination.open("rb") as file:
        loaded = pickle.load(file)
    assert loaded["value"] == 3
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_save_cleans_temporary_file_on_failure(tmp_path: Path) -> None:
    """Remove the temporary file and preserve the destination on failure."""
    destination = tmp_path / "sample.pkl"
    destination.write_bytes(b"existing")

    def fail_save(*args: object, **kwargs: object) -> None:
        raise RuntimeError("serialization failed")

    with pytest.raises(RuntimeError, match="serialization failed"):
        atomic_save({"value": 3}, fail_save, destination)

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]
