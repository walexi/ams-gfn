"""File-writing helpers."""

import os
import tempfile
from pathlib import Path
from typing import Any, Callable


def atomic_save(
    value: Any,
    save_callable: Callable[[Any, tempfile._TemporaryFileWrapper], None],
    save_path: str | Path,
) -> None:
    """Serialize ``value`` to ``save_path`` using atomic file replacement.

    The callback writes to a temporary file beside the destination, keeping
    replacement on the same filesystem. If serialization fails, the temporary
    file is removed and the destination is left untouched.

    Args:
        value: Object to serialize.
        save_callable: Function that writes ``value`` to the open temporary file.
        save_path: Final destination path.
    """
    destination = Path(save_path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            save_callable(value, temporary_file)
            os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def hash_filename(path: str | Path) -> str:
    """Return a hashed version of the filename suitable for use as a file ID."""
    import hashlib

    path_str = str(path)
    return hashlib.sha256(path_str.encode("utf-8")).hexdigest()
