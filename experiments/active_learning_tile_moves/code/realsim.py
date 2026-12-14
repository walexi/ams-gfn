"""Real tile moves from the baseline -> route, LVS, simulate. Layout = ((x,y,sx,sy) nm per tile)."""

import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import paths as P
import sim
import torch

NAME = "miller_ota_422"
T = P.INPUTS / "template"
U = NAME.upper()
B = P.INPUTS
PRE = sim.read_out(B / "simout_pre.out")[1]
BASE = np.log10(sim.pex(PRE, sim.read_out(B / "simout_post.out")[1]))
D0 = json.loads((T / "3_pnr/__placer_dump__.json").read_text())
alt = D0[2][0][1]
size = {l["concrete_name"]: l["bbox"][2:] for l in alt["leaves"]}
TILES = [x["instance_name"][2:] for x in alt["modules"][0]["instances"]]
WH = []
P0 = []
S0 = []
for x in alt["modules"][0]["instances"]:
    w, h = size[x["concrete_template_name"]]
    t = x["transformation"]
    WH.append((w, h))
    S0.append((t["sX"], t["sY"]))
    P0.append(
        (t["oX"] - (w if t["sX"] < 0 else 0), t["oY"] - (h if t["sY"] < 0 else 0))
    )
WH = torch.tensor(WH)
P0 = torch.tensor(P0)
S0 = torch.tensor(S0)
N = len(TILES)
PX, PY = 430, 420
K = 3
import itertools

GROUPS = [
    [TILES.index(n) for n in g]
    for g in [["M0", "M2", "M6"], ["M1", "M10"], ["M5", "M8"], ["M3", "M4"]]
]
PERMS = [list(itertools.permutations(range(len(g)))) for g in GROUPS]
NG = len(GROUPS)
L = NG + N
A = 20
SH = torch.tensor([(0, 0), (K * PX, 0), (-K * PX, 0), (0, K * PY), (0, -K * PY)])
MI = torch.tensor([(1, 1), (-1, 1), (1, -1), (-1, -1)])


def mask(step, pos):  # valid actions (B,A)
    n = len(pos)
    m = torch.zeros(n, A, dtype=torch.bool)
    if step < NG:
        m[:, : len(PERMS[step])] = True
        return m
    i = step - NG
    o = [j for j in range(N) if j != i]
    a = pos[:, None, i] + SH[None]
    b = a + WH[i]  # B,5,2
    c = pos[:, o][:, None]
    d = c + WH[o][None, None]  # B,1,10,2
    ov = ((a[:, :, None] < d) & (c < b[:, :, None])).all(-1).any(-1)  # B,5
    ok = ~ov
    ok[:, 0] = True
    return ok.repeat_interleave(4, 1)


def apply(step, pos, sg, act):
    pos = pos.clone()
    sg = sg.clone()
    if step < NG:
        g = GROUPS[step]
        pm = torch.tensor(PERMS[step])[act]
        pos[:, g] = pos[:, g].gather(1, pm[:, :, None].expand(-1, -1, 2))
        sg[:, g] = sg[:, g].gather(1, pm[:, :, None].expand(-1, -1, 2))
    else:
        i = step - NG
        pos[:, i] += SH[act // 4]
        sg[:, i] = sg[:, i] * MI[act % 4]
    return pos, sg


def start(n):
    return P0.expand(n, -1, -1).clone(), S0.expand(n, -1, -1).clone()


def rand(n, rng, noop=0.5):
    pos, sg = start(n)
    for s in range(L):
        m = mask(s, pos).float()
        a = torch.multinomial(m, 1, generator=rng)[:, 0]
        a = torch.where(torch.rand(n, generator=rng) < noop, 0, a)
        pos, sg = apply(s, pos, sg, a)
    return pos, sg


def key(pos, sg):
    p = pos - pos.amin(0)
    return tuple(p.flatten().tolist() + sg.flatten().tolist())


CACHE = P.WORK / "real.jsonl"
lock = threading.Lock()
cache = {}
# Layouts already simulated: the saved results, then new runs.
for c in (P.RESULTS / "real.jsonl", P.RESULTS / "real_al4.jsonl", CACHE):
    for l in c.read_text().splitlines() if c.exists() else []:
        r = json.loads(l)
        cache[tuple(r["k"])] = r


def one(k):
    if k in cache:
        return cache[k]
    t0 = time.time()
    p = np.array(k[: 2 * N]).reshape(N, 2)
    s = np.array(k[2 * N :]).reshape(N, 2)
    d = P.RUNS / uuid.uuid4().hex / NAME
    shutil.copytree(T, d)
    (d / f"{U}_0.gds").rename(d / "old.gds.bak")
    D = json.loads(json.dumps(D0))
    mod = D[2][0][1]["modules"][0]
    for i, x in enumerate(mod["instances"]):
        w, h = WH[i].tolist()
        x["transformation"] = {
            "oX": int(p[i, 0] + (w if s[i, 0] < 0 else 0)),
            "oY": int(p[i, 1] + (h if s[i, 1] < 0 else 0)),
            "sX": int(s[i, 0]),
            "sY": int(s[i, 1]),
        }
    e = (p + WH.numpy()).max(0)
    mod["bbox"] = [0, 0, int(-(-e[0] // PX) * PX), int(-(-e[1] // PY) * PY)]
    (d / "3_pnr/__placer_dump__.json").write_text(json.dumps(D))
    subprocess.run(
        [
            str(P.INPUTS / "schematic2layout_small"),
            str(d),
            "-p",
            str(P.OSIRIS / "0_install/pdk/SKY130_PDK"),
            "-w",
            str(d),
            "--flow_start=3_pnr:route",
        ],
        capture_output=True,
        env=P.ENV,
    )
    r = {
        "k": list(k),
        "routed": (d / f"{U}_0.gds").is_file(),
        "lvs": False,
        "pex": None,
        "area": float(e[0] * e[1] / 1e6),
    }
    if r["routed"]:
        subprocess.run(
            ["bash", str(P.INPUTS / "2_reroute_lvs.sh"), str(d)],
            capture_output=True,
            env=P.ENV,
        )
        q = (
            (d / "comp.out").read_text(errors="replace")
            if (d / "comp.out").is_file()
            else ""
        )
        r["lvs"] = "Circuits match" in q and "Netlists do not match" not in q
        if r["lvs"]:
            post = (d / "gds-extracted.spice").read_text().replace("$ **FLOATING", "")
            t = (sim.TEMPLATES / "miller_ota/miller_ota_post.spice").read_text()
            t = re.sub(r'"[^"]*/sky130A/', f'"{sim.LIB}/', t).replace(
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
                    f"{P.HERE}:{P.HERE}",
                    "-v",
                    f"{P.RUNS}:{P.RUNS}",
                    "-v",
                    f"{P.PDK}:{P.PDK}",
                    "-w",
                    str(d),
                    "osi-sim",
                    "bash",
                    "-c",
                    "ngspice -b post.spice > post.log 2>&1",
                ]
            )
            try:
                r["pex"] = [
                    float(v)
                    for v in np.log10(
                        sim.pex(PRE, sim.read_out(d / "simout_post.out")[1])
                    )
                ]
            except Exception as ex:
                r["err"] = str(ex)[:200]
    r["sec"] = time.time() - t0
    shutil.rmtree(d.parent)  # 6 MB each
    with lock:
        cache[k] = r
        with CACHE.open("a") as f:
            f.write(json.dumps(r) + "\n")
    return r


def simulate(ks, w=4):
    with ThreadPoolExecutor(w) as p:
        return list(p.map(one, ks))


def delta(r):
    return float(np.mean(r["pex"]) - BASE.mean()) if r["lvs"] and r["pex"] else None
