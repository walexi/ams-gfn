"""Route, check and simulate modified layouts of an OSIRIS baseline.

A layout is the baseline with some components moved or mirrored, given as a key:
the ``(x, y)`` of every component then its ``(sx, sy)`` mirroring, in nm. For
each new layout, ``OsirisSimulator`` copies the baseline's OSIRIS run, writes the
new positions into ALIGN's placer dump, re-routes it with OSIRIS, checks LVS and
extracts it (Magic, Netgen), then simulates it (ngspice), each step in a Docker
container. Results are cached in JSON lines files, so a layout is simulated once.
"""

import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ams_gfn.active_learning.spice import pex, read_out

# Pitch of the routing grid, in nm.
PX, PY = 430, 420


class OsirisSimulator:
    """Simulate layouts of one circuit around its OSIRIS baseline.

    Args:
        inputs_dir: Folder with the baseline's OSIRIS run (``template/``), its
            simulations (``simout_pre.out``, ``simout_post.out``) and the flow
            scripts. Its parent is mounted in the containers.
        osiris_root: OSIRIS checkout.
        pdk_root: Folder holding ``sky130A``.
        cache_path: JSON lines file where new results are appended.
        runs_dir: Where each layout is routed and simulated; deleted after.
        saved: Other result files to read first, e.g. from earlier runs.
        circuit: OSIRIS name of the circuit.
    """

    def __init__(
        self,
        inputs_dir: Path,
        osiris_root: Path,
        pdk_root: Path,
        cache_path: Path,
        runs_dir: Path,
        saved: Iterable[Path] = (),
        circuit: str = "miller_ota_422",
    ) -> None:
        """Read the baseline and the cached results."""
        self.inputs = Path(inputs_dir)
        self.template = self.inputs / "template"
        self.osiris = Path(osiris_root)
        self.pdk = Path(pdk_root)
        self.runs = Path(runs_dir)
        self.cache_path = Path(cache_path)
        self.circuit = circuit
        self.runs.mkdir(parents=True, exist_ok=True)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.exp_dir = self.inputs.parent
        self.env = {
            **os.environ,
            "EXP_DIR": str(self.exp_dir),
            "OSIRIS_ROOT": str(self.osiris),
            "PDK_ROOT": str(self.pdk),
            "AL_RUNS": str(self.runs),
        }

        self.pre = read_out(self.inputs / "simout_pre.out")[1]
        self.base = np.log10(
            pex(self.pre, read_out(self.inputs / "simout_post.out")[1])
        )
        self.dump = json.loads(
            (self.template / "3_pnr/__placer_dump__.json").read_text()
        )
        alt = self.dump[2][0][1]
        size = {leaf["concrete_name"]: leaf["bbox"][2:] for leaf in alt["leaves"]}
        instances = alt["modules"][0]["instances"]
        self.tiles = [x["instance_name"][2:] for x in instances]
        wh, p0, s0 = [], [], []
        for x in instances:
            w, h = size[x["concrete_template_name"]]
            t = x["transformation"]
            wh.append((w, h))
            s0.append((t["sX"], t["sY"]))
            # (left, bottom): OSIRIS's origin is on the other side when mirrored.
            p0.append(
                (
                    t["oX"] - (w if t["sX"] < 0 else 0),
                    t["oY"] - (h if t["sY"] < 0 else 0),
                )
            )
        self.wh = torch.tensor(wh)
        self.p0 = torch.tensor(p0)
        self.s0 = torch.tensor(s0)
        self.n = len(self.tiles)

        self.lock = threading.Lock()
        self.cache: dict[tuple, dict[str, Any]] = {}
        for path in (*saved, self.cache_path):
            path = Path(path)
            for line in path.read_text().splitlines() if path.exists() else []:
                r = json.loads(line)
                self.cache[tuple(r["k"])] = r

    @staticmethod
    def key(pos: torch.Tensor, sg: torch.Tensor) -> tuple:
        """Key of a layout: positions shifted to start at 0, then mirroring."""
        p = pos - pos.amin(0)
        return tuple(p.flatten().tolist() + sg.flatten().tolist())

    def delta(self, r: dict[str, Any]) -> float | None:
        """Mean log10 PEX minus the baseline's; ``None`` if LVS failed."""
        if r["lvs"] and r["pex"]:
            return float(np.mean(r["pex"]) - self.base.mean())
        return None

    def simulate(self, keys: Sequence[tuple], workers: int = 4) -> list[dict]:
        """Results of the given layouts, simulating those not in the cache."""
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(self.one, keys))

    def one(self, k: tuple) -> dict[str, Any]:
        """Result of one layout: routed, LVS, log10 PEX per band, area."""
        if k in self.cache:
            return self.cache[k]
        t0 = time.time()
        n, upper = self.n, self.circuit.upper()
        p = np.array(k[: 2 * n]).reshape(n, 2)
        s = np.array(k[2 * n :]).reshape(n, 2)
        d = self.runs / uuid.uuid4().hex / self.circuit
        shutil.copytree(self.template, d)
        (d / f"{upper}_0.gds").rename(d / "old.gds.bak")
        dump = json.loads(json.dumps(self.dump))
        mod = dump[2][0][1]["modules"][0]
        for i, x in enumerate(mod["instances"]):
            w, h = self.wh[i].tolist()
            x["transformation"] = {
                "oX": int(p[i, 0] + (w if s[i, 0] < 0 else 0)),
                "oY": int(p[i, 1] + (h if s[i, 1] < 0 else 0)),
                "sX": int(s[i, 0]),
                "sY": int(s[i, 1]),
            }
        e = (p + self.wh.numpy()).max(0)
        mod["bbox"] = [0, 0, int(-(-e[0] // PX) * PX), int(-(-e[1] // PY) * PY)]
        (d / "3_pnr/__placer_dump__.json").write_text(json.dumps(dump))
        subprocess.run(
            [
                str(self.inputs / "schematic2layout_small"),
                str(d),
                "-p",
                str(self.osiris / "0_install/pdk/SKY130_PDK"),
                "-w",
                str(d),
                "--flow_start=3_pnr:route",
            ],
            capture_output=True,
            env=self.env,
        )
        r: dict[str, Any] = {
            "k": list(k),
            "routed": (d / f"{upper}_0.gds").is_file(),
            "lvs": False,
            "pex": None,
            "area": float(e[0] * e[1] / 1e6),
        }
        if r["routed"]:
            subprocess.run(
                ["bash", str(self.inputs / "2_reroute_lvs.sh"), str(d)],
                capture_output=True,
                env=self.env,
            )
            comp = d / "comp.out"
            q = comp.read_text(errors="replace") if comp.is_file() else ""
            r["lvs"] = "Circuits match" in q and "Netlists do not match" not in q
            if r["lvs"]:
                self._simulate_post(d)
                try:
                    post = read_out(d / "simout_post.out")[1]
                    r["pex"] = [float(v) for v in np.log10(pex(self.pre, post))]
                except Exception as ex:
                    r["err"] = str(ex)[:200]
        r["sec"] = time.time() - t0
        shutil.rmtree(d.parent)  # 6 MB each
        with self.lock:
            self.cache[k] = r
            with self.cache_path.open("a") as f:
                f.write(json.dumps(r) + "\n")
        return r

    def _simulate_post(self, d: Path) -> None:
        """Run the post-layout ngspice simulation of the extracted layout."""
        family = self.circuit.rsplit("_", 1)[0]
        lib = str(self.pdk / "sky130A")
        post = (d / "gds-extracted.spice").read_text().replace("$ **FLOATING", "")
        netlists = self.osiris / "1_input/netlist"
        t = (netlists / family / f"{family}_post.spice").read_text()
        t = re.sub(r'"[^"]*/sky130A/', f'"{lib}/', t).replace(
            "sky130.lib.spice", "mid.lib.spice"
        )
        (d / "post.spice").write_text(t.replace("XXX", post))
        (d / ".spiceinit").write_text("set ngbehavior=hsa\nset ng_nomodcheck\n")
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "-v",
                f"{self.exp_dir}:{self.exp_dir}",
                "-v",
                f"{self.runs}:{self.runs}",
                "-v",
                f"{self.pdk}:{self.pdk}",
                "-w",
                str(d),
                "osi-sim",
                "bash",
                "-c",
                "ngspice -b post.spice > post.log 2>&1",
            ]
        )
