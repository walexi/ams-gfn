"""Where things are. Set OSIRIS_ROOT and PDK_ROOT if yours are elsewhere."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
INPUTS = HERE / "inputs"
RESULTS = HERE / "results"
WORK = HERE / "work"  # everything a run writes
OSIRIS = (
    Path(os.environ.get("OSIRIS_ROOT", "~/Downloads/osiris")).expanduser().resolve()
)
PDK = Path(os.environ.get("PDK_ROOT", HERE / "pdk")).expanduser().resolve()
# For the shell scripts in inputs/.
RUNS = Path(
    os.environ.get("AL_RUNS", WORK / "runs")
).resolve()  # each layout's files, deleted once simulated
ENV = {
    **os.environ,
    "EXP_DIR": str(HERE),
    "OSIRIS_ROOT": str(OSIRIS),
    "PDK_ROOT": str(PDK),
    "AL_RUNS": str(RUNS),
}
WORK.mkdir(exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO / "src"))
