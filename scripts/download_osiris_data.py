"""Download and assemble OSIRIS data from a Hugging Face repository.

Example:
    uv run python scripts/download_osiris_data.py \
        --output-dir /network/projects/amsgfn
"""

import argparse
import shutil
import stat
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


def _extract_zip(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            try:
                target.relative_to(root)
            except ValueError as error:
                raise ValueError(
                    f"Unsafe path in {archive.name}: {member.filename!r}"
                ) from error
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Symbolic link in {archive.name}: {member.filename!r}")
        zipped.extractall(destination)


def main() -> None:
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

    dataset_archive = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename="data/Osiris_Dataset.zip",
        )
    )
    code_archive = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename="code/osiris_code.zip",
        )
    )
    variants = Path(
        hf_hub_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            filename="viewer/variants.parquet",
        )
    )

    osiris = args.output_dir.expanduser() / "osiris"
    dataset_dir = osiris / "dataset"
    code_dir = osiris / "code"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    code_dir.mkdir(parents=True, exist_ok=True)

    _extract_zip(dataset_archive, dataset_dir)
    _extract_zip(code_archive, code_dir)
    shutil.copy2(variants, dataset_dir / "variants.parquet")
    print(f"OSIRIS data assembled at {osiris}")


if __name__ == "__main__":
    main()
