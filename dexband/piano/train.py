"""Train the residual policy: python -m dexband.piano.train OUT --train SONG... --dev SONG..."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch

from . import ppo
from .env import SCALE, Env, evaluate
from .listen import f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", help="folder for the checkpoints")
    p.add_argument("--train", nargs="+", required=True, help="song folders prepared with `dexband prepare`")
    p.add_argument("--dev", nargs="+", required=True, help="song folders used to pick the best checkpoint")
    p.add_argument("--n", type=int, default=4096, help="parallel worlds")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init")
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--std", type=float, default=0.2)
    p.add_argument("--kl", type=float, default=0.03)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--mb", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.96)
    p.add_argument("--ent", type=float, default=0.001)
    p.add_argument("--kl_end", type=float)
    a = p.parse_args()
    tr, dv = a.train, a.dev
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(len(tr), "training clips,", len(dv), "development clips", flush=True)
    ev = Env(dv, len(dv), train=False)
    env = Env(tr, a.n, a.seed)
    ag = ppo.Agent(env.obs_dim, 58, a.std).to(env.device)
    if a.init:
        ck = torch.load(a.init, map_location=env.device)
        ck.pop("sc", None)
        ag.load_state_dict(ck)
    em = copy.deepcopy(ag)
    save = lambda f: torch.save(em.state_dict() | {"sc": torch.tensor(SCALE)}, f)
    base = evaluate(ev, None)
    print(
        "obs",
        env.obs_dim,
        "| open loop dev F1",
        round(np.mean([f1(*v) for v in base.values()]), 3),
        {k: round(f1(*v), 2) for k, v in base.items()},
        flush=True,
    )
    best = [0]

    def hook(it, el):
        r = evaluate(ev, em)
        f = np.mean([f1(*v) for v in r.values()])
        print(f"   dev F1 {f:.3f}", {k: round(f1(*v), 2) for k, v in r.items()}, flush=True)
        save(out / "last.pt")
        if f > best[0]:
            best[0] = f
            save(out / "best.pt")

    ppo.train(
        env,
        ag,
        a.iters,
        horizon=a.horizon,
        lr=a.lr,
        kl_goal=a.kl,
        epochs=a.epochs,
        minibatches=a.mb,
        gamma=a.gamma,
        ent=a.ent,
        kl_end=a.kl_end,
        ema=em,
        hook=hook,
        every=a.every,
        log=lambda s: print(s, flush=True),
    )
    print("done, best development F1", best[0])


if __name__ == "__main__":
    main()
