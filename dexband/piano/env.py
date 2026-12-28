"""Residual reinforcement learning on the seated pianist: one policy for all songs, corrections on top of the open-loop controller."""

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from ..keys import LEAD, SOUND, F, key_max, key_y
from ..robot import ARM
from .listen import heard, match
from .reference import model
from .seated import TIP

SCALE = (0.25, 0.06)  # largest correction of a finger and of an arm target, rad
FUT = (1, 2, 4, 7, 11)  # the plan is shown this many control steps ahead
HZ, SUB = 300, 10  # physics rate in training, physics steps per control step


def load(songs):
    """Every song's controller tables and notes, padded to one length and indexed by control step."""
    R = [pickle.load(open(Path(s) / "reference.pkl", "rb")) for s in songs]
    T = max(r["T"] for r in R) + 16
    pad = lambda x: np.concatenate([x, np.repeat(x[-1:], T - len(x), 0)])
    M = max(len(r["notes"]) for r in R)
    B = {}
    for k in ("arm", "fing", "ctrl_f", "ctrl_a", "ptips"):
        B[k] = np.stack([pad(r[k]) for r in R]).astype(np.float32)
    B["T"] = np.array([r["T"] for r in R])
    n = len(R)
    B["on"] = np.full((n, M), 1e6, np.float32)
    B["key"] = np.zeros((n, M), int)
    B["near"] = np.full((n, T, 88), -1)
    B["want"] = np.zeros((n, T, 88), bool)
    B["free"] = np.ones((n, T, 88), bool)
    B["exp"] = np.full((n, T, 12), -1)
    B["nk"] = np.zeros((n, T, 10), int)
    B["nt"] = np.full((n, T, 10), 9.0, np.float32)
    B["hold"] = np.zeros((n, T, 10), bool)
    B["cur"] = np.full((n, T, 88), -1)
    B["up"] = np.full((n, T, 88), -1)
    B["fj"] = np.full((n, T, 10), -1)
    B["nk2"] = np.zeros((n, T, 10), int)
    B["nt2"] = np.full((n, T, 10), 9.0, np.float32)
    t = np.arange(T) / 30
    for i, r in enumerate(R):
        for h, k, on, off in r["notes"]:
            B["want"][i, (t >= on) & (t < off), k] = True
            B["free"][i, (t >= on - 0.14) & (t < off + 0.12), k] = False
        dist = np.full((T, 88), 1e6)
        for j, (h, k, on, off) in enumerate(r["notes"]):
            B["on"][i, j], B["key"][i, j] = on, k
            q = np.abs(t + 0.5 / 30 - on)
            c = q < np.minimum(dist[:, k], 0.135)
            B["near"][i, c, k] = j
            dist[c, k] = q[c]
            e = min(int(np.floor((on + 0.1) * 30)) + 1, T - 1)
            s = np.where(B["exp"][i, e] < 0)[0]
            B["exp"][i, e, s[0]] = j if len(s) else -1
        for j, (h, k, on, off) in enumerate(r["notes"]):
            B["cur"][i, (t >= on) & (t < off), k] = j
            if any(q == k and on - 0.5 < x < on and y > on - 0.3 for _, q, x, y in r["notes"]):
                B["up"][i, (t >= on - 0.09) & (t < on - 0.01), k] = j  # struck again soon: the key has to come up first
        for f in range(10):
            mine = sorted(
                (j for j, g in enumerate(r["finger"]) if 5 * r["notes"][j][0] + g == f), key=lambda j: r["notes"][j][2]
            )
            for a, j in reversed(list(enumerate(mine))):
                c = t < r["notes"][j][3]
                B["fj"][i, c, f] = j
                z = r["notes"][mine[a + 1]] if a + 1 < len(mine) else None
                B["nk2"][i, c, f] = z[1] if z else r["notes"][j][1]
                B["nt2"][i, c, f] = z[2] - t[c] if z else 9.0
            for (h, k, on, off), g in sorted(zip(r["notes"], r["finger"]), key=lambda z: -z[0][2]):
                if 5 * h + g == f:
                    c = t < off
                    B["nk"][i, c, f] = k
                    B["nt"][i, c, f] = on - t[c]
                    B["hold"][i, (t >= on) & (t < off), f] = True
    return B


class Env:
    """N worlds in MuJoCo Warp. Observation: fingertips against the plan, the keys near them, the next two notes of every
    finger, joint errors, the last action. Action: 14 arm and 44 finger target offsets added to the open-loop controller.
    Reward: a right key sounding in time, against late, wrong, missed and unreleased notes."""

    def __init__(s, songs, N, seed=0, train=True, cap=150):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        wp.config.quiet = True
        wp.init()
        s.wp, s.mjw = wp, mjw
        s.device = dev = "cuda:0"
        s.songs, s.num_envs, s.training, s.cap = songs, N, train, cap
        m = model(HZ)
        s.m = m
        s.B = {k: torch.as_tensor(v, device=dev) for k, v in load(songs).items()}
        s.mw = mjw.put_model(m)
        s.dw = mjw.put_data(m, mujoco.MjData(m), nworld=N, nconmax=120, njmax=800)
        s.mw.opt.warn_overflow = 0
        s.njmax = 800
        g = lambda x: wp.to_torch(x)
        s.qp, s.qv, s.ct, s.xp, s.xm, s.ws = (
            g(s.dw.qpos),
            g(s.dw.qvel),
            g(s.dw.ctrl),
            g(s.dw.xpos),
            g(s.dw.xquat),
            g(s.dw.qacc_warmstart),
        )
        ix = lambda v: torch.tensor(v, device=dev)
        s.aq = ix([m.joint(f"{q}_{a}_joint").qposadr[0] for q in ("left", "right") for a in ARM])
        s.fq = ix([int(m.jnt_qposadr[m.actuator_trnid[a, 0]]) for a in range(44)])
        s.kq = ix([m.joint(f"object_key_{k:02d}_hinge").qposadr[0] for k in range(88)])
        s.tb = ix([m.body(f"{q}_{f}_fingertip").id for q in ("left", "right") for f in F])
        s.to = torch.tensor([TIP[f] for _ in range(2) for f in F], device=dev, dtype=torch.float32)
        s.jq = torch.cat([s.aq, s.fq])
        lim = np.array([m.jnt_range[m.actuator_trnid[a, 0]] for a in range(44)])
        s.lo, s.hi = (torch.tensor(lim[:, i], device=dev, dtype=torch.float32) for i in (0, 1))
        s.kmax = torch.tensor([key_max(k) for k in range(88)], device=dev, dtype=torch.float32)
        s.ky = torch.tensor(np.asarray(key_y), device=dev, dtype=torch.float32)
        s.gen = torch.Generator(device=dev).manual_seed(seed)
        mjw.forward(s.mw, s.dw)
        with wp.ScopedCapture() as c:
            mjw.step(s.mw, s.dw)
        s.gs = c.graph
        with wp.ScopedCapture() as c:
            mjw.kinematics(s.mw, s.dw)
        s.gk = c.graph
        z = lambda *a, **k: torch.zeros(N, *a, device=dev, **k)
        s.song, s.t, s.age = z(dtype=torch.long), z(dtype=torch.long), z(dtype=torch.long)
        s.last, s.snd, s.done_n = z(58), z(88, dtype=torch.bool), z(s.B["on"].shape[1], dtype=torch.bool)
        s.act_dim = 58
        s.scale = SCALE
        s.nefc = wp.to_torch(s.dw.nefc)
        s.weight = torch.ones(len(songs), device=dev)
        s.obs_dim = s.reset().shape[1]

    def tips(s):
        q = s.xm[:, s.tb]
        u, v = q[..., 1:], s.to.expand(s.num_envs, 10, 3)
        c = 2 * torch.cross(u, v, dim=-1)
        return s.xp[:, s.tb] + v + q[..., :1] * c + torch.cross(u, c, dim=-1)

    def place(s, mask, start=None):
        i = mask.nonzero().squeeze(-1)
        n = len(i)
        if n == 0:
            return
        if start is None:
            s.song[i] = torch.multinomial(s.weight, n, True, generator=s.gen)
            T = s.B["T"][s.song[i]]
            u = torch.rand(n, device=s.device, generator=s.gen)
            s.t[i] = torch.where(torch.rand(n, device=s.device, generator=s.gen) < 0.2, 0, (u * (T - 45)).long())
        else:
            s.song[i], s.t[i] = start
        g, t = s.song[i], s.t[i]
        q = torch.zeros(n, s.qp.shape[1], device=s.device)
        q[:, s.aq] = s.B["arm"][g, t]
        q[:, s.fq] = s.B["fing"][g, t]
        v = torch.zeros(n, s.qv.shape[1], device=s.device)
        v[:, s.aq] = (s.B["arm"][g, t + 1] - s.B["arm"][g, t]) * 30
        v[:, s.fq] = (s.B["fing"][g, t + 1] - s.B["fing"][g, t]) * 30
        s.qp[i], s.qv[i], s.ws[i] = q, v, 0
        s.last[i] = 0
        s.snd[i] = False
        s.age[i] = 0
        s.done_n[i] = s.B["on"][g] < t[:, None] / 30 + 0.06  # notes already under way are not asked for

    def reset(s):
        s.place(torch.ones(s.num_envs, dtype=torch.bool, device=s.device))
        s.wp.capture_launch(s.gk)
        return s.obs()

    def obs(s):
        B, g, t = s.B, s.song, s.t
        tip = s.tips()
        q, v = s.qp[:, s.jq], s.qv[:, s.jq]
        ref = torch.cat([B["arm"][g, t], B["fing"][g, t]], 1)
        fut = torch.cat([(B["ptips"][g, t + k] - tip) for k in FUT], -1)
        kd = s.qp[:, s.kq] / s.kmax
        nk, nt, ho = B["nk"][g, t], B["nt"][g, t], B["hold"][g, t].float()
        near = (tip[:, :, None, 1] - s.ky).abs().topk(3, -1, largest=False).indices
        nd = torch.gather(kd[:, None].expand(-1, 10, -1), 2, near)
        fr = torch.gather(B["free"][g, t].float()[:, None].expand(-1, 10, -1), 2, near)
        fj = B["fj"][g, t]
        done = torch.gather(s.done_n, 1, fj.clamp(min=0)) & (fj >= 0)
        nk2, nt2 = B["nk2"][g, t], B["nt2"][g, t]
        again = ((nk2 == nk) & (nt2 < 2)).float()
        snd = torch.gather(s.snd, 1, nk).float()
        return torch.cat(
            [
                done.float(),
                snd,
                again,
                nt2.clamp(-0.5, 0.6) * 4,
                torch.gather(kd, 1, nk2),
                (fut * 25).clamp(-4, 4).flatten(1),
                torch.gather(kd, 1, nk),
                (nt.clamp(-0.5, 0.6) * 4),
                ho,
                nd.flatten(1),
                (nd * fr).flatten(1),
                ((q - ref) * 6).clamp(-4, 4),
                (v * 0.1).clamp(-4, 4),
                ref,
                s.last,
            ],
            1,
        )

    def step(s, a, log=None):
        B, g, t = s.B, s.song, s.t
        s.ct[:, :44] = (B["ctrl_f"][g, t] + s.scale[0] * a[:, 14:]).clamp(s.lo, s.hi)
        hit = torch.zeros(s.num_envs, device=s.device)
        bad = hit.clone()
        late = hit.clone()
        ca = B["ctrl_a"][g, t]
        near = B["near"][g, t]
        for k in range(SUB):
            if k % 2 == 0:
                s.ct[:, 44:] = ca[:, k // 2] + s.scale[1] * a[:, :14]
            s.wp.capture_launch(s.gs)
            if log is not None:
                log.append(s.qp[:, s.kq].clone())
            if k % 2 == 1:
                d = s.qp[:, s.kq]
                new = ~s.snd & (d >= s.kmax - SOUND)
                s.snd = (s.snd | new) & (d >= 0.6 * s.kmax)
                tau = (t * SUB + k)[:, None] / HZ
                j = near.clamp(min=0)
                ok = (
                    new
                    & (near >= 0)
                    & ~torch.gather(s.done_n, 1, j)
                    & ((tau - torch.gather(B["on"][g], 1, j)).abs() <= 0.1)
                )
                er = (tau - torch.gather(B["on"][g], 1, j)).abs() * ok
                hit += ok.sum(1)
                late += er.sum(1)
                bad += (new & ~ok).sum(1)
                w = ok.nonzero()
                s.done_n[w[:, 0], j[w[:, 0], w[:, 1]]] = True
        s.wp.capture_launch(s.gk)
        s.t = t = t + 1
        s.age += 1
        x = B["exp"][g, t]
        miss = ((x >= 0) & ~torch.gather(s.done_n, 1, x.clamp(min=0))).sum(1).float()
        kd = (s.qp[:, s.kq] / s.kmax).clamp(0, 1.1)
        want = B["want"][g, t]
        cur, up = B["cur"][g, t], B["up"][g, t]
        struck = torch.gather(s.done_n, 1, cur.clamp(min=0)) & (cur >= 0)
        hold = ((kd / 0.93).clamp(max=1) * want * (struck | ~s.snd)).sum(1) - want.sum(1)
        stuck = ((up >= 0) & s.snd & ~torch.gather(s.done_n, 1, up.clamp(min=0))).sum(1).float()
        tip = s.tips()
        err = (B["ptips"][g, t] - tip).norm(dim=-1)
        tr = torch.exp(-((err / 0.012) ** 2)).mean(1)
        stray = ((kd - 0.25).clamp(min=0) * B["free"][g, t]).sum(1)
        aerr = (s.qp[:, s.aq] - B["arm"][g, t]).abs().amax(1)
        r = (
            1.0 * hit
            - 3.0 * late
            - 1.0 * bad
            - 1.0 * miss
            - 0.35 * stuck
            + 0.10 * hold
            + 0.10 * tr
            - 0.15 * stray
            - 0.004 * a.pow(2).sum(1) / 5
            - 0.01 * (a - s.last).pow(2).sum(1) / 5
        )
        s.last = a.clone()
        fail = (aerr > 0.7) | ~torch.isfinite(s.qp).all(1) | (s.qv.abs().amax(1) > 200)
        r = torch.nan_to_num(r - 3.0 * fail, nan=-3.0).clamp(-8, 8)
        end = t >= B["T"][g] - 1
        tout = (s.age >= s.cap) & ~fail & ~end
        info = {
            "hit": hit.mean(),
            "bad": bad.mean(),
            "miss": miss.mean(),
            "stuck": stuck.mean(),
            "track": tr.mean(),
            "fail": fail.float().mean(),
            "act": a.abs().mean(),
            "over": (s.nefc >= s.njmax).float().mean(),
            "nefc": s.nefc.max().float(),
        }
        if not s.training:
            return s.obs(), r, end | fail, tout, info
        done = fail | end | tout
        s.place(done)
        if bool(done.any()):
            s.wp.capture_launch(s.gk)
        return torch.nan_to_num(s.obs()), r, done, tout, info


def evaluate(env, agent):
    """Whole songs from the start, no resets, deterministic; scored like everywhere else (all original notes, dropped ones are missed)."""
    n = env.num_envs
    env.place(
        torch.ones(n, dtype=torch.bool, device=env.device),
        (torch.arange(n, device=env.device) % len(env.songs), torch.zeros(n, dtype=torch.long, device=env.device)),
    )
    env.wp.capture_launch(env.gk)
    o = env.obs()
    log = []
    T = int(env.B["T"].max())
    for i in range(T - 1):
        a = agent.act(torch.nan_to_num(o)) if agent else torch.zeros(n, 58, device=env.device)
        o, *_ = env.step(a, log)
        env.t = env.t.clamp(max=int(env.B["on"].shape[0] and env.B["arm"].shape[1] - 14))
    L = torch.stack(log).cpu().numpy()
    out = {}
    for i, song in enumerate(env.songs):
        J = json.load(open(Path(song) / "score.json"))
        out[song] = match([(k, a + LEAD) for k, a, _ in J["full"]], heard(L[: int(env.B["T"][i]) * SUB, i]), 0.1)
    return out
