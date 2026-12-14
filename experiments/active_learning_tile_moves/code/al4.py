"""Active learning with the project's own GFlowNet, starting from the baseline.

    python al4.py <seed> <arm> [radius]     arms: random, gfn or ppo + _al, _lcb or _rand

Uses ``BaselineMovesEnv`` (component, position, mirror, stop), the project's
``PlacementPolicy`` and the ``gflownet`` library's trainer.
"""

import json
import os
import sys
import time
import warnings
from functools import partial

warnings.filterwarnings("ignore")
import numpy as np
import paths as P
import realsim as E
import torch
from gflownet.gflownet import GFlowNetAgent
from gflownet.losses.trajectorybalance import TrajectoryBalance
from gflownet.policy.base import Policy
from gflownet.proxy.base import Proxy
from gflownet.utils.logger import Logger
from omegaconf import OmegaConf
from scipy.stats import spearmanr

from ams_gfn.gflownet.baseline_moves import BaselineMovesEnv
from ams_gfn.gflownet.policy import PlacementPolicy
from ams_gfn.models.gp import GPSurrogate

torch.set_num_threads(2)
N = E.N
BETA, NB, ROUNDS, POOL, KAPPA = 8.0, 20, 4, 200, 1.0
PPO_ENT = float(os.environ.get("PPO_ENT", 0.01))
FIRST_STEPS, MORE_STEPS, BATCH = 1500, 800, 32
NET = dict(
    C0="net12 OUT",
    R0="out1 net12",
    M0="net10 INM net11",
    M2="out1 INP net11",
    M6="OUT vbias",
    M1="net11 vbias",
    M10="vbias",
    M5="OUT out1",
    M3="out1 net10",
    M4="net10",
    M8="vbias",
)
NETS = [
    {"name": n, "components": [i for i, t in enumerate(E.TILES) if n in NET[t].split()]}
    for n in ["net12", "OUT", "out1", "net10", "net11", "vbias"]
]


def make_env(radius):
    return BaselineMovesEnv(
        names=E.TILES,
        sizes_nm=E.WH.tolist(),
        baseline_nm=E.P0.tolist(),
        nets=NETS,
        radius=radius,
        step_nm=(2 * E.PX, 2 * E.PY),
    )


def gfeat(pos, rel):
    c, b = (pos + E.WH / 2).float() / 1000, (E.P0 + E.WH / 2).float() / 1000
    return torch.cat(
        [
            ((c - c.mean(1, keepdim=True)) - (b - b.mean(0))).flatten(1),
            rel.float().flatten(1),
        ],
        1,
    )


class MovesProxy(Proxy):
    """Normalised GP prediction, plus a prior: each tile moves with probability 1/2.

    Without the prior, layouts with many moved tiles would win only because there
    are many more of them.
    """

    def __init__(self, env, **kw):
        super().__init__(
            reward_function="exponential",
            reward_function_kwargs={"beta": -BETA, "alpha": 1.0},
            **kw,
        )
        self.env, self.logn = env, torch.tensor(env.n_options).float().log()

    def set_gp(self, gp, y):
        self.gp, self.mu, self.sd = gp, y.mean(), y.std()

    def score(self, s):
        return (
            self.gp.predict(gfeat(*self.env.decode(s)).double()).mean[:, 0].float()
            - self.mu
        ) / self.sd

    def __call__(self, s):
        moved = (s[..., 0] >= 0).float().cpu()
        return (self.score(s) + (moved @ self.logn) / BETA).to(self.float)


class NoEval:
    def set_agent(self, a):
        pass

    def should_eval(self, i):
        return False

    def should_eval_top_k(self, i):
        return False

    def should_log_train(self, i):
        return False

    def should_checkpoint(self, i):
        return False


def make_agent(env_maker, proxy, seed, tag):
    env = env_maker()
    fw = PlacementPolicy(
        OmegaConf.create(
            dict(type="placement", n_hid=64, conv_channels=16, n_graph_layers=2)
        ),
        env,
        "cpu",
        32,
    )
    bw = Policy(None, env, "cpu", 32)
    loss = TrajectoryBalance(
        forward_policy=fw, backward_policy=bw, device="cpu", float_precision=32
    )
    losses, comp = [], loss.compute

    def rec(*a, **k):
        o = comp(*a, **k)
        losses.append(o["all"].item())
        return o

    loss.compute = rec
    opt = OmegaConf.create(
        dict(
            method="adam",
            lr=1e-3,
            adam_beta1=0.9,
            adam_beta2=0.999,
            lr_z_mult=50,
            z_dim=16,
            lr_decay_period=100000,
            lr_decay_gamma=0.5,
            train_to_sample_ratio=1,
            clip_grad_norm=10.0,
            bootstrap_tau=0.0,
            n_train_steps=FIRST_STEPS,
            batch_size=dict(
                forward=BATCH,
                backward_dataset=0,
                backward_replay_reward=0,
                backward_replay_loss=0,
            ),
        )
    )
    logger = Logger(
        config=opt,
        do=OmegaConf.create(dict(online=False, times=False)),
        project_name="x",
        logdir=OmegaConf.create(
            dict(root=str(P.WORK / f"gfn_{tag}"), ckpts="ckpts", overwrite=True)
        ),
        lightweight=True,
        debug=False,
        run_name_date=False,
        run_name_job=False,
        progressbar={"skip": True, "n_iters_mean": 100},
    )
    return GFlowNetAgent(
        env_maker=env_maker,
        proxy=proxy,
        seed=seed,
        device="cpu",
        float_precision=32,
        loss=loss,
        optimizer=opt,
        buffers={},
        forward_policy=fw,
        backward_policy=bw,
        mask_invalid_actions=True,
        temperature_logits=1.0,
        random_action_prob=0.1,
        logger=logger,
        evaluator=NoEval(),
    ), losses


class PPO:
    """PPO on the same environment and policy network, rewarded by the GP only."""

    def __init__(self, agent, proxy):
        self.agent, self.proxy, self.env = agent, proxy, agent.env
        agent.random_action_prob = 0.0
        self.V = torch.nn.Sequential(
            torch.nn.Linear(self.env.policy_input_dim, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 1),
        )
        self.pi = agent.forward_policy
        self.params = list(self.pi.model.parameters()) + list(self.V.parameters())
        self.opt = torch.optim.Adam(self.params, lr=1e-3)

    def train(self, steps):
        hist = []
        for _ in range(steps):
            with torch.no_grad():
                b, _ = self.agent.sample_batch(
                    n_forward=BATCH, train=True, collect_forwards_masks=True
                )
            x = b.get_parents(policy=True)
            m = b.get_masks_forward(of_parents=True)
            ac = b.get_actions()
            ti = b.get_trajectory_indices(consecutive=True)
            done = b.get_done()
            r = torch.zeros(b.get_n_trajectories())
            r[ti[done]] = -self.proxy.score(
                self.env.states2proxy(b.get_states(policy=False))
            )[done]
            n = torch.bincount(ti)
            left = torch.zeros(len(ti))
            seen = torch.zeros(len(n))
            for k, j in enumerate(ti.tolist()):  # steps of a trajectory are in order
                seen[j] += 1
                left[k] = n[j] - seen[j]
            G = 0.99**left * r[ti]
            a = torch.tensor(
                [self.env.action2index(tuple(int(v) for v in q)) for q in ac]
            )
            lp = lambda: self.pi(x).masked_fill(m, -1e9).log_softmax(1)
            with torch.no_grad():
                q0 = lp().gather(1, a[:, None])[:, 0]
                adv = G - self.V(x)[:, 0]
                adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            for _ in range(3):
                l = lp()
                ra = (l.gather(1, a[:, None])[:, 0] - q0).exp()
                ent = -(l.exp() * l.clamp(min=-50)).sum(1).mean()
                loss = (
                    -torch.min(ra * adv, ra.clamp(0.8, 1.2) * adv).mean()
                    - PPO_ENT * ent
                    + 0.5 * ((self.V(x)[:, 0] - G) ** 2).mean()
                )
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.params, 0.5)
                self.opt.step()
            hist.append(-r.mean().item())
        return hist


def rand_states(env, n, rng):
    """Random moves from the proxy's prior: each tile moves with probability 1/2."""
    out = []
    for _ in range(n):
        s = list(env.source)
        for c in rng.permutation(N):
            if rng.random() < 0.5:
                continue
            ys, xs = np.nonzero(env.free_cells(s, c))
            opt = [
                (x, y, o)
                for x, y in zip(xs, ys)
                for o in range(4)
                if (x, y, o) != (env.radius, env.radius, 0)
            ]
            s[4 + 3 * c : 7 + 3 * c] = [int(v) for v in opt[rng.integers(len(opt))]]
        out.append(s)
    return out


def layouts(env, states):
    pos, rel = env.decode(env.states2proxy(states))
    return pos, rel, [E.key(p, r * E.S0) for p, r in zip(pos, rel)]


def get_test(env):
    pos, rel, ks = layouts(env, rand_states(env, 60, np.random.default_rng(777)))
    R = E.simulate(ks, 2)
    ix = [i for i, r in enumerate(R) if E.delta(r) is not None]
    return gfeat(pos[ix], rel[ix]), np.array([E.delta(R[i]) for i in ix])


def run(arm, seed, radius):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(1000 + seed)
    maker = partial(make_env, radius)
    env = maker()
    test = get_test(env)
    print("# test", len(test[1]), test[1].std(), flush=True)
    seen = {E.key(E.P0, E.S0)}

    def pick(ks, order, n):
        out = []
        for i in order:
            if ks[i] not in seen:
                seen.add(ks[i])
                out.append(i)
            if len(out) == n:
                break
        return out

    st = rand_states(env, 60, rng)
    pos, rel, ks = layouts(env, st)
    sel = pick(ks, range(len(ks)), NB)
    X = gfeat(pos[sel], rel[sel])
    R = E.simulate([ks[i] for i in sel], 2)
    agent, extra, recs = None, {}, []
    for rd in range(ROUNDS + 1):
        vi = [i for i, r in enumerate(R) if E.delta(r) is not None]
        y = torch.tensor([E.delta(R[i]) for i in vi])
        gp = GPSurrogate(n_targets=1)
        gp.fit(X[vi], y[:, None])
        tm = gp.predict(test[0].double()).mean[:, 0].numpy()
        b = min((R[i] for i in vi), key=E.delta)
        lv = [E.delta(r) for r in R[-NB:] if E.delta(r) is not None]
        rec = dict(
            arm=arm,
            seed=seed,
            radius=radius,
            round=rd,
            n=len(R),
            mae=float(np.abs(tm - test[1]).mean()),
            rho=float(spearmanr(tm, test[1])[0]),
            best=E.delta(b),
            best_pex=b["pex"],
            best_area=b["area"],
            lvs_batch=len(lv),
            mean_batch=float(np.mean(lv)) if lv else None,
            **extra,
        )
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        if rd == ROUNDS:
            break
        t0 = time.time()
        if arm == "random":
            st = rand_states(env, 200, rng)
            pos, rel, ks = layouts(env, st)
            order, extra = range(len(ks)), {}
        else:
            if agent is None:
                proxy = MovesProxy(env, device="cpu", float_precision=32)
                proxy.set_gp(gp, y)
                agent, losses = make_agent(maker, proxy, seed, f"{arm}_{seed}_{radius}")
                steps = FIRST_STEPS
                if arm.startswith("ppo"):
                    ppo = PPO(agent, proxy)
            else:
                proxy.set_gp(gp, y)
                steps = MORE_STEPS
                agent.it = agent.n_train_steps + 1
                agent.n_train_steps += MORE_STEPS
            if arm.startswith("ppo"):
                losses = ppo.train(steps)
            else:
                agent.train()
            batch, _ = agent.sample_batch(n_forward=POOL, train=False)
            st = batch.get_terminating_states()
            pos, rel, ks = layouts(env, st)
            pr = gp.predict(gfeat(pos, rel).double())
            order = (
                (pr.mean - KAPPA * pr.std)[:, 0].argsort().tolist()
                if arm.endswith("_lcb")
                else pr.std[:, 0].argsort(descending=True).tolist()
                if arm.endswith("_al")
                else range(POOL)
            )
            u = np.array(st)[:, 4:].reshape(POOL, N, 3)
            d = (u[:, None] != u[None]).any(-1).sum(-1)
            extra = dict(
                uniq=len(set(ks)),
                div=float(d.sum() / (POOL * (POOL - 1))),
                moved=float((u[..., 0] >= 0).sum(1).mean()),
                pred=float(pr.mean.mean()),
                loss=float(np.mean(losses[-50:])),
                sec=time.time() - t0,
            )
        sel = pick(ks, order, NB)
        if len(sel) < NB:  # collapsed: fill up with 20% random actions
            print("# only", len(sel), "new layouts", flush=True)
            extra["filled"] = NB - len(sel)
            keep = agent.random_action_prob
            agent.random_action_prob = 0.2
            while len(sel) < NB:
                b, _ = agent.sample_batch(n_forward=POOL, train=True)
                p2, r2, k2 = layouts(env, b.get_terminating_states())
                n0 = len(ks)
                pos, rel, ks = torch.cat([pos, p2]), torch.cat([rel, r2]), ks + k2
                sel += pick(ks, range(n0, len(ks)), NB - len(sel))
            agent.random_action_prob = keep
        X = torch.cat([X, gfeat(pos[sel], rel[sel])])
        R = R + E.simulate([ks[i] for i in sel], 2)
    return recs


if __name__ == "__main__":
    seed, arm = int(sys.argv[1]), sys.argv[2]
    radius = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    json.dump(
        run(arm, seed, radius), open(P.WORK / f"res4_{arm}_{seed}_r{radius}.json", "w")
    )
