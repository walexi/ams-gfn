"""Simulate layouts as OSIRIS does and compute their 3-band PEX.

Usage: sim.py <case folder> ...   (folders w/<case>/<circuit>/ already LVS'd)
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import paths as P

TEMPLATES = P.OSIRIS / "1_input/netlist"
LIB = str(P.PDK / "sky130A")


def read_out(path):
    """Frequency-ordered real part of v(OUT), as OSIRIS's write_out does."""
    lines = path.read_text().split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("Values:")) + 1
    rows = [l for l in lines[i:] if l.strip()]
    freq = [float(l.split(",")[0].split("\t")[-1]) for l in rows[0::2]]
    out = [float(l.split(",")[0].split("\t")[-1]) for l in rows[1::2]]
    return np.array(freq), np.array(out)


def pex(pre, post):
    n = len(pre) // 3
    bands = [(0, n), (n, 2 * n), (2 * n, len(pre))]
    return [float(np.sqrt(((pre[a:b] - post[a:b]) ** 2).mean())) for a, b in bands]


def simulate(d):
    name = d.name
    family = name.rsplit("_", 1)[0]
    sim = d / "sim"
    sim.mkdir(exist_ok=True)
    post = (d / "gds-extracted.spice").read_text().replace("$ **FLOATING", "")
    lines = (d / f"{name}.lvs.spice").read_text().split("\n")
    lines = [l for l in lines if l and "Created" not in l]
    pre = "\n".join(lines[1:-1]).replace("e-6", "")
    (sim / ".spiceinit").write_text("set ngbehavior=hsa\nset ng_nomodcheck\n")
    for kind, body in (("pre", pre), ("post", post)):
        t = (TEMPLATES / family / f"{family}_{kind}.spice").read_text()
        t = re.sub(r'"[^"]*/sky130A/', f'"{LIB}/', t)
        (sim / f"{kind}.spice").write_text(t.replace("XXX", body))
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{P.HERE}:{P.HERE}",
            "-v",
            f"{P.PDK}:{P.PDK}",
            "-w",
            str(sim),
            "osi-sim",
            "bash",
            "-c",
            "ngspice -b pre.spice > pre.log 2>&1; ngspice -b post.spice > post.log 2>&1",
        ],
        check=False,
    )
    f, a = read_out(sim / "simout_pre.out")
    _, b = read_out(sim / "simout_post.out")
    return len(f), pex(a, b)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        d = Path(arg)
        try:
            n, p = simulate(d)
            print(
                d.parent.name,
                n,
                ["%.6f" % x for x in p],
                "energy %.3f" % np.log10(p).mean(),
                flush=True,
            )
        except Exception as e:
            print(d.parent.name, "FAILED", type(e).__name__, e, flush=True)
