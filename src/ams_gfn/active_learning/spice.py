"""Read ngspice results and compute the PEX score, as OSIRIS does."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def read_out(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read an ngspice AC output file, as OSIRIS's ``write_out`` writes it.

    Args:
        path: The ``.out`` file.

    Returns:
        The frequencies and the real part of ``v(OUT)``, in file order.
    """
    lines = path.read_text().split("\n")
    i = next(k for k, line in enumerate(lines) if line.startswith("Values:")) + 1
    rows = [line for line in lines[i:] if line.strip()]
    freq = [float(row.split(",")[0].split("\t")[-1]) for row in rows[0::2]]
    out = [float(row.split(",")[0].split("\t")[-1]) for row in rows[1::2]]
    return np.array(freq), np.array(out)


def pex(
    pre: Sequence[float] | np.ndarray, post: Sequence[float] | np.ndarray
) -> list[float]:
    """PEX score: RMS difference between pre- and post-layout responses.

    The frequencies are split into 3 equal bands, one score per band.

    Args:
        pre: Response without parasitics.
        post: Response with the extracted parasitics, at the same frequencies.

    Returns:
        The score of each band, from low to high frequencies.
    """
    pre, post = np.asarray(pre), np.asarray(post)
    n = len(pre) // 3
    bands = [(0, n), (n, 2 * n), (2 * n, len(pre))]
    return [float(np.sqrt(((pre[a:b] - post[a:b]) ** 2).mean())) for a, b in bands]
