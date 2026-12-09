"""Tests for atomic file-writing helpers."""

from pathlib import Path

import pytest
import torch

from ams_gfn.utils import files as files_module
from ams_gfn.utils.files import atomic_torch_save


def test_atomic_torch_save_writes_and_replaces_file(tmp_path: Path) -> None:
    """Save a readable checkpoint and leave no temporary files behind."""
    destination = tmp_path / "sample.pt"
    atomic_torch_save({"value": torch.tensor([3])}, destination)

    loaded = torch.load(destination, weights_only=False)
    assert loaded["value"].item() == 3
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_torch_save_cleans_temporary_file_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Remove the temporary file and preserve the destination on failure."""
    destination = tmp_path / "sample.pt"
    destination.write_bytes(b"existing")

    def fail_save(*args: object, **kwargs: object) -> None:
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(files_module.torch, "save", fail_save)

    with pytest.raises(RuntimeError, match="serialization failed"):
        atomic_torch_save({"value": 3}, destination)

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]
