"""Download and assemble OSIRIS data from a Hugging Face repository.

Example:
    uv run python scripts/download_osiris_data.py \
        --output-dir /network/projects/amsgfn

Downloaded archives are kept under osiris/downloads/ and extracted under
osiris/dataset/ and osiris/code/.
"""

import argparse
import shutil
import stat
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from tqdm import tqdm


def _extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        members = zipped.infolist()
        for member in members:
            target = (destination / member.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as error:
                raise ValueError(
                    f"Unsafe path in {archive.name}: {member.filename!r}"
                ) from error
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(
                    f"Symbolic link in {archive.name}: {member.filename!r}"
                )

        total_size = sum(
            member.file_size for member in members if not member.is_dir()
        )
        with tqdm(
            total=total_size,
            desc=f"Extracting {archive.name}",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            disable=False,
        ) as progress:
            for member in members:
                target = destination / member.filename
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue

                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("wb") as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
                        progress.update(len(chunk))


def _download_file(repo_id: str, filename: str, download_dir: Path) -> Path:
    print(f"Downloading {filename} from {repo_id}...", flush=True)
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=download_dir,
            token=True,
            tqdm_class=tqdm,
        )
    )
    print(f"Downloaded {filename} to {downloaded}", flush=True)
    return downloaded


def main() -> None:
    """Download files and assemble the OSIRIS dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="hardware-fab/osiris",
        help="Hugging Face dataset repository ID (default: hardware-fab/osiris)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd(),
        help="Folder under which osiris/ will be created (default: current directory)",
    )
    args = parser.parse_args()

    osiris = args.output_dir.expanduser() / "osiris"
    downloads_dir = osiris / "downloads"
    dataset_dir = osiris / "dataset"
    code_dir = osiris / "code"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    code_dir.mkdir(parents=True, exist_ok=True)

    dataset_archive = _download_file(
        args.repo_id, "data/Osiris_Dataset.zip", downloads_dir
    )
    code_archive = _download_file(
        args.repo_id, "code/osiris_code.zip", downloads_dir
    )
    variants = _download_file(
        args.repo_id, "viewer/variants.parquet", downloads_dir
    )

    # _extract_zip(dataset_archive, dataset_dir)
    # _extract_zip(code_archive, code_dir)
    shutil.copy2(variants, dataset_dir / "osiris.parquet")
    print(f"OSIRIS data assembled at {osiris}")


if __name__ == "__main__":
    main()
