"""Play one song in plain C MuJoCo at 600 Hz (not the simulator the policy was trained in) and score it."""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..keys import LEAD, SOUND, F, key_max, key_y
from ..paths import POLICY
from ..robot import ARM
from . import env as E
from . import ppo
from .listen import f1, heard, match
from .reference import model
from .seated import TIP


def play(song, policy=POLICY, step=mujoco.mj_step):
    """policy=None plays the open-loop controller. step is replaced when several robots share one world (see band.py)."""
    torch.set_num_threads(1)
    hz = 600
    m = model(hz)
    d = mujoco.MjData(m)
    s = object.__new__(E.Env)
    s.device = "cpu"
    s.num_envs = 1
    s.B = {k: torch.as_tensor(v) for k, v in E.load([song]).items()}
    ix = torch.tensor  # same observation code as in training
    s.aq = ix([m.joint(f"{q}_{x}_joint").qposadr[0] for q in ("left", "right") for x in ARM])
    s.fq = ix([int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in range(44)])
    s.kq = ix([m.joint(f"object_key_{k:02d}_hinge").qposadr[0] for k in range(88)])
    s.tb = ix([m.body(f"{q}_{f}_fingertip").id for q in ("left", "right") for f in F])
    s.to = ix([TIP[f] for _ in range(2) for f in F], dtype=torch.float32)
    s.jq = torch.cat([s.aq, s.fq])
    s.kmax = ix([key_max(k) for k in range(88)], dtype=torch.float32)
    s.ky = ix(np.asarray(key_y), dtype=torch.float32)
    lim = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(44)])
    s.song = torch.zeros(1, dtype=torch.long)
    s.t = torch.zeros(1, dtype=torch.long)
    s.last = torch.zeros(1, 58)
    s.snd = torch.zeros(1, 88, dtype=torch.bool)
    s.done_n = torch.zeros(1, s.B["on"].shape[1], dtype=torch.bool)
    T = int(s.B["T"][0])
    ag = None
    s.scale = E.SCALE
    if policy:
        sd = torch.load(policy, map_location="cpu", weights_only=True)
        s.scale = tuple(float(x) for x in sd.pop("sc"))
        ag = ppo.Agent(sd["norm.m"].shape[0], 58)
        ag.load_state_dict(sd)
    d.qpos[s.aq.numpy()] = s.B["arm"][0, 0]
    d.qpos[s.fq.numpy()] = s.B["fing"][0, 0]
    d.qvel[s.aq.numpy()] = (s.B["arm"][0, 1] - s.B["arm"][0, 0]) * 30
    d.qvel[s.fq.numpy()] = (s.B["fing"][0, 1] - s.B["fing"][0, 0]) * 30
    mujoco.mj_forward(m, d)
    log, Q, A = [], [], []
    n = hz // 30
    kq = s.kq.numpy()
    f32 = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32)[None]
    sat = 0
    for i in range(T):
        s.t[0] = i
        s.qp, s.qv, s.xp, s.xm = f32(d.qpos), f32(d.qvel), f32(d.xpos), f32(d.xquat)
        a = ag.act(s.obs()) if ag else torch.zeros(1, 58)
        s.last = a
        a = a[0].double().numpy()
        d.ctrl[:44] = np.clip(s.B["ctrl_f"][0, i].numpy() + s.scale[0] * a[14:], lim[:, 0], lim[:, 1])
        Q.append(d.qpos.copy())
        A.append(a)
        for k in range(n):
            d.ctrl[44:] = s.B["ctrl_a"][0, i, k * 5 // n].numpy() + s.scale[1] * a[:14]
            step(m, d)
            if k % 2 == 1:
                log.append(d.qpos[kq].copy())
            if k % 4 == 3:
                z = torch.as_tensor(d.qpos[kq], dtype=torch.float32)[None]
                new = ~s.snd & (z >= s.kmax - SOUND)
                s.snd = (s.snd | new) & (z >= 0.6 * s.kmax)
                near = s.B["near"][0:1, i]
                j = near.clamp(min=0)
                ok = (
                    new
                    & (near >= 0)
                    & ~torch.gather(s.done_n, 1, j)
                    & (((i * 10 + k // 2) / 300 - torch.gather(s.B["on"], 1, j)).abs() <= 0.1)
                )
                s.done_n[0, j[ok]] = True
        sat += (np.abs(d.actuator_force[44:]) > 0.99 * m.actuator_forcerange[44:, 1]).mean()
    L = np.array(log)
    want = [(k, x + LEAD) for k, x, _ in json.load(open(Path(song) / "score.json"))["full"]]
    notes = heard(L)
    return dict(
        f1_50=f1(*match(want, notes, 0.05)),
        f1_100=f1(*match(want, notes, 0.1)),
        hits=match(want, notes, 0.05),
        want=want,
        heard=notes,
        Q=np.array(Q),
        saturated=sat / T,  # share of arm torques at the motor limit
        correction=float(np.abs(A).mean()),
    )
