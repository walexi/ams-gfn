"""Tests for the OSIRIS data download script."""

import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest

script_path = Path(__file__).parents[1] / "scripts" / "download_osiris_data.py"
script_spec = importlib.util.spec_from_file_location(
    "download_osiris_data", script_path
)
assert script_spec is not None and script_spec.loader is not None
download_script = importlib.util.module_from_spec(script_spec)
script_spec.loader.exec_module(download_script)


def test_extract_zip_shows_progress_and_writes_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Show byte progress while extracting the archive's file contents."""
    archive = tmp_path / "sample.zip"
    payload = b"data" * 1000
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("nested/data.bin", payload)

    destination = tmp_path / "output"
    download_script._extract_zip(archive, destination)

    assert (destination / "nested/data.bin").read_bytes() == payload
    assert "Extracting sample.zip" in capsys.readouterr().err


def test_download_file_uses_saved_token_and_visible_download_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Use cached HF credentials and report the downloaded archive path."""
    download_dir = tmp_path / "osiris" / "downloads"
    calls: list[dict[str, object]] = []
    expected_path = download_dir / "data" / "archive.zip"

    def fake_hf_hub_download(**kwargs: object) -> str:
        calls.append(kwargs)
        expected_path.parent.mkdir(parents=True, exist_ok=True)
        expected_path.touch()
        return str(expected_path)

    monkeypatch.setattr(download_script, "hf_hub_download", fake_hf_hub_download)

    result = download_script._download_file(
        "hardware-fab/osiris", "data/archive.zip", download_dir
    )

    assert result == expected_path
    assert expected_path.is_file()
    assert calls[0]["token"] is True
    assert calls[0]["local_dir"] == download_dir
    assert calls[0]["tqdm_class"] is download_script.tqdm
    assert "Downloading data/archive.zip" in capsys.readouterr().out
