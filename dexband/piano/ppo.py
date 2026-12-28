"""Small PPO shared by the instruments.  env: num_envs, obs_dim, act_dim, device, reset()->obs, step(a)->(obs, reward, done, timeout, info)."""

import math
import time

import torch
import torch.nn as nn


class Norm(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.register_buffer("m", torch.zeros(n))
        s.register_buffer("v", torch.ones(n))
        s.register_buffer("c", torch.tensor(1e-4))

    def update(s, x):
        b = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        d = m - s.m
        t = s.c + b
        s.v = (s.v * s.c + v * b + d * d * s.c * b / t) / t
        s.m = s.m + d * b / t
        s.c = torch.minimum(t, torch.tensor(5e7, device=t.device))

    def forward(s, x):
        return ((x - s.m) / (s.v + 1e-4).sqrt()).clamp(-8, 8)


def mlp(i, o, h=(512, 512, 256)):
    L = []
    for a, b in zip((i, *h), h):
        L += [nn.Linear(a, b), nn.LayerNorm(b), nn.ELU()]
    return nn.Sequential(*L, nn.Linear(h[-1], o))


class Agent(nn.Module):
    """Gaussian policy whose mean starts at exactly zero, so training starts from the open-loop controller."""

    def __init__(s, no, na, std=0.35):
        super().__init__()
        s.norm = Norm(no)
        s.pi = mlp(no, na)
        s.vf = mlp(no, 1)
        s.log_std = nn.Parameter(torch.full((na,), math.log(std)))
        nn.init.zeros_(s.pi[-1].weight)
        nn.init.zeros_(s.pi[-1].bias)

    def dist(s, x):
        return torch.distributions.Normal(
            s.pi(x), s.log_std.clamp(-3.5, 0).exp().expand(x.shape[0], -1), validate_args=False
        )

    @torch.no_grad()
    def act(s, o):
        return s.pi(s.norm(o)).clamp(-1, 1)


def train(
    env,
    agent,
    iters,
    horizon=16,
    epochs=4,
    minibatches=4,
    lr=5e-4,
    gamma=0.96,
    lam=0.95,
    clip=0.2,
    ent=0.001,
    kl_goal=0.012,
    vf=1.0,
    hook=None,
    every=25,
    log=print,
    ema=None,
    kl_end=None,
):
    dev = env.device
    N, H = env.num_envs, horizon
    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    o = env.reset()
    agent.norm.update(o)
    t0 = time.time()
    acc = {}
    O = torch.zeros(H, N, env.obs_dim, device=dev)
    A = torch.zeros(H, N, env.act_dim, device=dev)
    P, R, D, V, TO = (torch.zeros(H, N, device=dev) for _ in range(5))
    kl0 = kl_goal
    for it in range(iters):
        if kl_end:
            kl_goal = kl0 * (kl_end / kl0) ** (it / max(iters - 1, 1))  # smaller and smaller policy changes
        with torch.no_grad():
            for t in range(H):
                x = agent.norm(o)
                d = agent.dist(x)
                a = d.sample()
                O[t] = o
                A[t] = a
                P[t] = d.log_prob(a).sum(-1)
                V[t] = agent.vf(x).squeeze(-1)
                o, r, done, tout, info = env.step(a.clamp(-1, 1))
                R[t] = r + gamma * V[t] * tout
                D[t] = done.float()
                for k, v in info.items():
                    acc[k] = acc.get(k, 0) + v.detach() / (H * every)
            nv = agent.vf(agent.norm(o)).squeeze(-1)
            G = torch.zeros_like(R)
            g = 0
            for t in reversed(range(H)):
                nxt = nv if t == H - 1 else V[t + 1]
                g = R[t] + gamma * nxt * (1 - D[t]) - V[t] + gamma * lam * (1 - D[t]) * g
                G[t] = g
            RET = G + V
            adv = (G - G.mean()) / (G.std() + 1e-6)
            agent.norm.update(O.reshape(-1, env.obs_dim)[::4])
            x = agent.norm(O.reshape(-1, env.obs_dim))
            a, p, ad, ret, v0 = (
                A.reshape(-1, env.act_dim),
                P.reshape(-1),
                adv.reshape(-1),
                RET.reshape(-1),
                V.reshape(-1),
            )
            od = agent.dist(x)
            mu0, sd0 = od.mean, od.stddev
            p = od.log_prob(a).sum(-1)
        B = len(p)
        kls = []
        for _ in range(epochs):
            for ix in torch.randperm(B, device=dev).chunk(minibatches):
                d = agent.dist(x[ix])
                lp = d.log_prob(a[ix]).sum(-1)
                ra = (lp - p[ix]).exp()
                v = agent.vf(x[ix]).squeeze(-1)
                vc = v0[ix] + (v - v0[ix]).clamp(-0.5, 0.5)
                loss = (
                    -torch.min(ra * ad[ix], ra.clamp(1 - clip, 1 + clip) * ad[ix]).mean()
                    + vf * torch.max((v - ret[ix]) ** 2, (vc - ret[ix]) ** 2).mean()
                    - ent * d.entropy().sum(-1).mean()
                    + 1e-3 * (d.mean.abs() - 1).clamp(min=0).pow(2).sum(-1).mean()
                )
                with torch.no_grad():
                    kl = (
                        (
                            torch.log(d.stddev / sd0[ix])
                            + (sd0[ix] ** 2 + (mu0[ix] - d.mean) ** 2) / (2 * d.stddev**2)
                            - 0.5
                        )
                        .sum(-1)
                        .mean()
                    )
                    kls.append(kl)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                opt.step()
            k = float(kls[-1])
            lr = max(lr / 1.5, 1e-5) if k > 2 * kl_goal else min(lr * 1.5, 1.5e-3) if k < 0.5 * kl_goal else lr
            for q in opt.param_groups:
                q["lr"] = lr
        if ema is not None:
            with torch.no_grad():
                w = min(0.02, 1.0) if it > 50 else 0.2
                for q, z in zip(ema.parameters(), agent.parameters()):
                    q.lerp_(z, w)
                for q, z in zip(ema.buffers(), agent.buffers()):
                    q.copy_(z)
        if (it + 1) % every == 0:
            el = time.time() - t0
            log(
                f"it {it + 1:5d} {(it + 1) * N * H / 1e6:7.1f}M {(it + 1) * N * H / el / 1e3:5.1f}k/s {el / 60:5.1f}min R {float(R.mean()):+.3f} kl {k:.4f} lr {lr:.1e} std {float(agent.log_std.exp().mean()):.2f} | "
                + " ".join(f"{q} {float(v):.3f}" for q, v in acc.items())
            )
            acc = {}
            if hook:
                hook(it + 1, el)
