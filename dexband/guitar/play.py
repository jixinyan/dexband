"""Tablature -> hand and pick trajectories -> whole-chain IK -> inverse dynamics + PD in contact physics -> what the guitar sounded."""

import copy

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from ..keys import LEAD
from ..paths import need
from ..robot import ARM, KD, KP, LIMIT
from ..robot import FINGERS as F
from . import tab
from .ik import PICKHAND, RSEED, Chain, left_res, right_res
from .model import ACTION, GUITAR_XML, NF, OPEN, PICK_U, POSE, PTIP, RS, STR_N, fret_u, gap, press_u, sv

KP_, KD_, LIM_ = (np.array([D[a] for a in ARM], float) for D in (KP, KD, LIMIT))
SEP = 0.018
HZ, RK = 600, 100  # start delay, physics rate, reference and finger-command rate
CF = dict(
    lead=0.055,
    lift=0.05,
    hover=0.009,
    idle=0.012,
    depth=0.0010,
    force=3.0,
    stroke=0.08,
    over=0.0014,
    clear=0.0050,
    vmin=0.05,
    warm=0.004,
    smooth=0.07,
    smooth3=0.04,
    smoothr3=0.012,
    wsm=0.02,
    stiff=1.5,
    shift=0.42,
    wsr=0.03,
    smoothr=0.15,
    wa=0.003,
    force2=4.5,
    depth2=0.0025,
    away=0.0,
)


def quint(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (10 - 15 * x + 6 * x * x)


TOP = STR_N - ACTION + RS  # top of a string held on its fret


class Path1:
    """Piecewise minimum-jerk path through (time, value) knots."""

    def __init__(self, k):
        k = sorted(k, key=lambda a: a[0])
        self.t = np.array([a[0] for a in k])
        self.x = np.array([np.atleast_1d(a[1]) for a in k], float)

    def __call__(self, t):
        i = (
            np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
            if len(self.t) > 1
            else np.zeros(len(t), int)
        )
        j = np.minimum(i + 1, len(self.t) - 1)
        w = quint((t - self.t[i]) / np.maximum(self.t[j] - self.t[i], 1e-6))
        return self.x[i] + w[:, None] * (self.x[j] - self.x[i])


def trajectories(ev, notes, T, cf=CF):
    """Targets at RK Hz: left fingertips (T,4,3), weights (T,4), press level (T,4); pick tip (T,3)."""
    t = np.arange(T) / RK
    tips = np.empty((T, 4, 3))
    W = np.empty((T, 4))
    press = np.zeros((T, 4))
    fscale = np.ones((T, 4))
    pairs = []
    on = [min(notes[n[3]][1] for n in e["notes"]) + LEAD for e in ev]
    # hand position: change it between the last use of the old one and the next note
    kp = [(0, ev[0]["p"])]
    for a, b in zip(range(len(ev) - 1), range(1, len(ev))):
        if ev[a]["p"] != ev[b]["p"]:
            g = on[b] - on[a]
            t1 = on[b] - min(cf["lead"], 0.3 * g) - 0.02
            t0 = max(on[a] + 0.07, on[b] - cf["lead"] - cf["shift"]) if g > 0.2 else on[a] + 0.25 * g
            kp += [(t0, ev[a]["p"]), (max(t1, t0 + 0.02), ev[b]["p"])]
    pos = Path1(kp + [(t[-1] + 1, ev[-1]["p"])])(t)[:, 0]
    cs = Path1(
        [(0, np.mean([n[0] for n in ev[0]["notes"]]))]
        + [(o - 0.03, np.mean([n[0] for n in e["notes"]])) for o, e in zip(on, ev)]
        + [(t[-1] + 1, np.mean([n[0] for n in ev[-1]["notes"]]))]
    )(t)[:, 0]
    at = [tab.where(e["notes"]) for e in ev]
    use = [[] for _ in range(4)]
    bystring = [[] for _ in range(6)]
    for i, e in enumerate(ev):
        for s, f, k, n in e["notes"]:
            bystring[s].append((on[i], f, k))
            if k >= 0 and use[k] and use[k][-1][0] == on[i] and use[k][-1][3] == f:
                use[k][-1][2] = (use[k][-1][2] + s) / 2
                use[k][-1][1] = max(use[k][-1][1], notes[n][2] + LEAD)
                bystring[s][-1] = (on[i], f, k)
            elif k >= 0:
                use[k].append([on[i], notes[n][2] + LEAD, s, f, at[i][k]])
    for k in range(4):
        iu = np.array(
            [press_u(np.clip(pos + k, 1, NF)), sv(cs, press_u(np.clip(pos + k, 1, NF))), np.full(T, cf["idle"])]
        ).T
        tips[:, k] = iu
        w = np.full(T, 0.12)
        H = []
        for a, off, s, f, u0 in use[
            k
        ]:  # merge repeated use of one place into one hold when there is no time or need to lift
            if (
                H
                and (H[-1][2], H[-1][3]) == (s, f)
                and abs(H[-1][5] - u0) < 0.003
                and (a - H[-1][1] < 0.30)
                and not any(
                    H[-1][4] < x < a and g != f for q in {int(np.floor(s)), int(np.ceil(s))} for x, g, _ in bystring[q]
                )
            ):
                H[-1][1] = max(off, H[-1][1])
                H[-1][4] = a
            else:
                H.append([a, off, s, f, a, u0])
        for j, (a, off, s, f, last, u0) in enumerate(H):
            prev_on = max([x for x in on if x < a - 0.01], default=a - 0.5)
            lead = min(cf["lead"], 0.35 * (a - prev_on))
            x = np.array([u0, sv(s, u0)])
            if (
                cf["away"] and s % 1 == 0
            ):  # an open neighbour string must ring while this finger is down: lean to the other side
                nb = [
                    q
                    for q in (-1, 1)
                    if 0 <= s + q < 6 and any(a - 0.03 < y < off + 0.05 and g == 0 for y, g, _ in bystring[int(s + q)])
                ]
                if len(nb) == 1:
                    x[1] -= cf["away"] * np.sign(sv(s + 1, u0) - sv(s, u0)) * nb[0]
            mine = {int(np.floor(s)), int(np.ceil(s))}
            same = [y for q in mine for y, g, kk in bystring[q] if y > last + 0.01]
            end = max(off, last + 0.06)
            if same:
                nx = min(same)
                end = min(
                    end, nx - min(cf["lead"], 0.35 * (nx - last)) - 0.015
                )  # leave before the string is needed for something else
            for kk in range(4):  # another finger needs this space: let go before it lands
                if kk != k:
                    for a2, _, s2, f2, u2 in use[kk]:
                        if a2 > last + 0.01 and (u2 - u0) * (kk - k) < tab.SIDE - 0.001 and (s2, f2) != (s, f):
                            end = min(end, a2 - min(cf["lead"], 0.35 * (a2 - last)) - 0.085)
                            break
            for i2, e2 in enumerate(ev):  # the hand moves away: let go before it starts
                if on[i2] > last + 0.01 and abs(f - e2["p"] - k) > 1:
                    g = on[i2] - last
                    end = min(
                        end,
                        on[i2]
                        - min(cf["lead"], 0.35 * g)
                        - min(0.16 + 1.2 * abs(float(fret_u(e2["p"]) - fret_u(max(f - k, 1)))), 0.5 * g),
                    )
                    break
            if j + 1 < len(H):
                nx, _, s2, f2, _, u2 = H[j + 1][:6]
                d = np.hypot(u2 - u0, sv(s2, u2) - x[1])
                end = min(end, nx - min(cf["lead"], 0.35 * (nx - last)) - (0.085 + 1.0 * d))
            end = max(end, last + 0.06)
            H[j] = [a, end, s, f, last, a - lead, end, x]
        kn = []
        kz = []
        for j, h in enumerate(H):
            a, x = h[5], h[7]
            e = h[6]
            kn += [(a - 0.012, x), (e + 0.008, x)]
            kz += [
                (a - 0.06 if not j else max(a - 0.06, (H[j - 1][6] + a) / 2), 1.0),
                (a, 0.0),
                (e, 0.0),
                (min(e + cf["lift"], (e + H[j + 1][5]) / 2) if j + 1 < len(H) else e + cf["lift"], 1.0),
            ]
        if H:
            act = np.zeros(T)
            uv = Path1([(0, H[0][7])] + kn + [(t[-1] + 1, H[-1][7])])(t)
            kz = sorted(kz)
            fix = [(-1, 1.0)]
            for q in kz:
                fix.append((max(q[0], fix[-1][0] + 0.004), q[1]))
            z = Path1(fix + [(t[-1] + 5, 1.0)])(t)[:, 0]
            for h in H:
                act = np.maximum(act, np.clip(np.minimum((t - h[5] + 0.30) / 0.22, (h[6] + 0.22 - t) / 0.20), 0, 1))
            act = quint(act)
            tips[:, k, :2] = act[:, None] * uv + (1 - act)[:, None] * iu[:, :2]
            hv = act * cf["hover"] + (1 - act) * cf["idle"]
            two = np.zeros(T)
            for h in H:
                if h[2] % 1:
                    two = np.maximum(two, quint(np.minimum((t - h[5] + 0.12) / 0.1, (h[6] + 0.1 - t) / 0.1)))
                    pairs.append((k, h[5], h[6], h[7][0]))
            lo = TOP - cf["depth"] - two * (cf["depth2"] - cf["depth"])
            fscale[:, k] = 1 + two * (cf["force2"] / cf["force"] - 1)
            tips[:, k, 2] = lo + z * (TOP + hv - lo)
            w = 0.12 + 0.88 * act
            press[:, k] = np.clip(1 - z * (TOP + hv - lo) / (TOP - lo), 0, 1)
            press[:, k] = np.maximum(
                press[:, k],
                np.array(
                    [quint(np.clip(np.minimum((t - h[5] + 0.008) / 0.02, (h[6] + 0.004 - t) / 0.02), 0, 1)) for h in H]
                ).max(0),
            )
        W[:, k] = w
    for _ in range(12):  # neighbours keep a finger's width along the neck; the less busy one gives way
        for k in range(3):
            de = np.maximum(SEP - (tips[:, k + 1, 0] - tips[:, k, 0]), 0) * (np.minimum(W[:, k], W[:, k + 1]) < 0.97)
            a, b = 1.02 - W[:, k], 1.02 - W[:, k + 1]
            tips[:, k, 0] -= de * a / (a + b)
            tips[:, k + 1, 0] += de * b / (a + b)
    # pick: one stroke per onset group (two when the strings are not neighbours), direction chosen by dynamic programming
    G = []
    for i, e in enumerate(ev):
        S = sorted(n[0] for n in e["notes"])
        runs = [[S[0]]]
        for s in S[1:]:
            runs[-1].append(s) if s == runs[-1][-1] + 1 else runs.append([s])
        for r, q in enumerate(runs):
            tn = {n[0]: notes[n[3]][1] + LEAD for n in e["notes"]}
            G.append(
                (np.mean([tn[s] for s in q]) + 0.05 * (r - (len(runs) - 1) / 2), q[0], q[-1], tn[q[-1]] - tn[q[0]])
            )
    best = {0: (0, ()), 1: (0, ())}  # direction 0: low E -> high e
    for i, (tt, a, b, sp) in enumerate(G):
        new = {}
        for d in (0, 1):
            st = a if d == 0 else b + 1
            c = []
            for d0, (c0, h) in best.items():
                wd = 40 * max(0, -sp if d == 0 else sp)
                if i == 0:
                    c.append((d * 0.1 + wd, (d,)))
                    continue
                pa, pb = G[i - 1][1:3]
                en = pb + 1 if d0 == 0 else pa
                gapt = tt - G[i - 1][0]
                c.append((c0 + wd + abs(en - st) * (1 + 0.15 / max(gapt, 0.03)) + (0.5 if en != st else 0), h + (d,)))
            new[d] = min(c)
        best = new
    dirs = min(best.values())[1]
    dc = lambda g: float((g - 3) * gap(PICK_U))
    lo, hi = STR_N + RS - cf["over"], STR_N + RS + cf["clear"]
    kv, kn = [], []
    st = []
    for i, ((tt, a, b, vel), d) in enumerate(zip(G, dirs)):
        g0, g1 = (a, b + 1) if d == 0 else (b + 1, a)
        Ts = cf["stroke"] + 0.012 * (b - a) + 1.6 * abs(vel)
        st.append((tt, g0, g1, Ts))
    for i, (tt, g0, g1, Ts) in enumerate(st):
        pe = st[i - 1][0] + st[i - 1][3] / 2 if i else -1
        ne = st[i + 1][0] - st[i + 1][3] / 2 if i + 1 < len(st) else 1e9
        s0, s1 = tt - Ts / 2, tt + Ts / 2
        if s0 < pe:
            mid = (s0 + pe) / 2
            s0 = mid
        if s1 > ne:
            s1 = (s1 + ne) / 2
        kv += [(s0, dc(g0)), (s1, dc(g1))]
        up0 = i == 0 or st[i - 1][2] != g0 or s0 - pe > 0.25
        up1 = i + 1 == len(st) or st[i + 1][1] != g1 or ne - s1 > 0.25
        g = max(s0 - pe, 0.004)
        h = max(ne - s1, 0.004)
        kn += (
            ([(s0 - min(0.06, 0.45 * g), hi)] if up0 else [])
            + [(s0, lo), (s1, lo)]
            + ([(s1 + min(0.06, 0.45 * h), hi)] if up1 else [])
        )

    def mono(k):
        k = sorted(k, key=lambda a: a[0])
        o = [k[0]]
        for q in k[1:]:
            o.append((max(q[0], o[-1][0] + 0.002), q[1]))
        return o

    kv, kn = mono([(-2, kv[0][1])] + kv), mono([(-2, hi)] + kn)
    pick = np.c_[
        np.full(T, PICK_U), Path1(kv + [(t[-1] + 5, kv[-1][1])])(t)[:, 0], Path1(kn + [(t[-1] + 5, kn[-1][1])])(t)[:, 0]
    ]
    return dict(tips=tips, W=W, press=press, fscale=fscale, pairs=pairs, pick=pick, pos=pos, strokes=st, dirs=dirs)


class Guitar:
    def __init__(self, pose=POSE, hz=HZ):
        self.m = m = mujoco.MjModel.from_xml_path(str(need(GUITAR_XML)))
        m.opt.timestep = 1 / hz
        self.d = mujoco.MjData(m)
        self.hz = hz
        self.pose = pose
        self.L, self.R = Chain(m, "left"), Chain(m, "right", hand=False)
        self.fr = np.array([[m.joint(f"gt_s{s}f{f:02d}").qposadr[0] for f in range(1, NF + 1)] for s in range(6)])
        self.ps = np.array([m.joint(f"gt_p{s}").qposadr[0] for s in range(6)])
        self.act = {m.joint(int(m.actuator_trnid[a, 0])).name: a for a in range(m.nu)}
        self.rh = self.R.hand
        v = []
        for n in self.rh:
            f, j = n.removeprefix("right_").split("_", 1)
            k = ["CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP"] if f == "thumb" else ["MCP_FE", "MCP_AA", "PIP", "DIP"]
            v.append(PICKHAND[f][k.index(j)] if j in k else 0)
        self.rq = np.array(v, float)
        self.ra = np.array([m.joint(n).qposadr[0] for n in self.rh])
        self.rv = np.array([m.joint(n).dofadr[0] for n in self.rh])
        self.R.d.qpos[self.ra] = self.rq
        self.names = self.L.names + self.R.names + self.rh
        self.qa = np.array([m.joint(n).qposadr[0] for n in self.names])
        self.va = np.array([m.joint(n).dofadr[0] for n in self.names])
        self.arm = np.r_[np.arange(7), len(self.L.names) + np.arange(7)]
        self.fing = np.setdiff1d(np.arange(len(self.names)), self.arm)
        self.L.guitar(pose)
        self.R.guitar(pose)
        self.fa = np.array([self.act[self.names[i]] for i in self.fing])
        self.kpf = m.actuator_gainprm[self.fa, 0]
        self.kdf = -m.actuator_biasprm[self.fa, 2]
        self.lf = np.arange(7, len(self.L.names))
        self.lv = self.va[self.lf]
        self.fk = [np.array([i for i, x in enumerate(self.L.names[7:]) if x.startswith("left_" + f)]) for f in F[1:]]
        self.gid = m.body("gt_guitar").id
        self.pg = m.geom("gt_pick").id

    def ik(self, tr, cf=CF):
        """Joint references at RK Hz, and the IK error of the pressing fingers and of the pick (mm). Pass 1 finds where the arm wants to be, it is smoothed; pass 2 lets the fingers do the fast part."""
        T = len(tr["pick"])
        L, R = self.L, self.R
        Q = np.empty((T, len(self.names)))
        eL = np.zeros((T, 4))
        eR = np.zeros(T)
        qr = RSEED.copy()
        nl = len(L.names)
        st = 4
        idx = np.arange(0, T, st)
        raw = np.empty((len(idx), nl))

        def res(i, idle=1.0):
            return left_res(
                {f: tr["tips"][i, k] for k, f in enumerate(F[1:])},
                {f: max(tr["W"][i, k] * (idle if tr["W"][i, k] < 0.13 else 1), 0.02) for k, f in enumerate(F[1:])},
                thumb=(np.array([press_u(tr["pos"][i] + 1), 0.012, -0.036]), 0.05),
            )

        for h, i in enumerate(idx):
            if h == 0:
                rnd = np.random.default_rng(0)
                C = [
                    L.lm(
                        np.clip(np.r_[L.rest[:7] + rnd.normal(0, 0.6 * (k > 0), 7), L.rest[7:]], L.lo, L.hi), res(i), 60
                    )
                    for k in range(24)
                ]
                ql = min(C, key=lambda c: c[1])[0]
            else:
                ql, _ = L.lm(
                    ql, res(i, 0.5), 10, ws=np.r_[np.full(7, cf["warm"]), np.full(nl - 7, 0.0006)], qp=ql.copy()
                )
            raw[h] = ql
        arm = CubicSpline(idx / RK, gaussian_filter1d(raw[:, :7], cf["smooth"] * RK / st, axis=0, mode="nearest"))(
            np.arange(T) / RK
        )
        ql = raw[0]
        wq = np.r_[np.full(7, cf["wsm"]), np.full(nl - 7, 0.0015)]
        rawr = np.empty((len(idx), 7))
        for h, i in enumerate(idx):
            qr, _ = R.lm(
                qr, right_res(tr["pick"][i]), 60 if h == 0 else 8, wq=0.0004, qr=RSEED, ws=0.0002, qp=qr.copy()
            )
            rawr[h] = qr
        armr = CubicSpline(idx / RK, gaussian_filter1d(rawr[:, :4], cf["smoothr"] * RK / st, axis=0, mode="nearest"))(
            np.arange(T) / RK
        )
        qr = rawr[0].copy()
        for h in tr["pairs"]:  # one finger on two strings: shift it so that both strings are met at the same height
            i = int(np.clip((h[1] + h[2]) / 2 * RK, 0, T - 1))
            k = h[0]
            L.set(raw[min(i // st, len(raw) - 1)])
            X = L.V[F[k + 1]] @ L.d.xmat[L.bid[F[k + 1]]].reshape(3, 3).T + L.d.xpos[L.bid[F[k + 1]]]
            X = (X - L.o) @ L.R
            X[:, 1] -= L.support(F[k + 1], L.R[:, 2]) @ L.R[:, 1] - L.o @ L.R[:, 1]
            w = gap(h[3]) / 2
            low = lambda v: X[np.abs(X[:, 1] - v) < 0.0016, 2].min(initial=1.0)
            D = np.linspace(-0.003, 0.003, 25)
            c = [abs(low(-w - x) - low(w - x)) for x in D]
            dv = D[int(np.argmin(c))]
            a, b = int(max(h[1] - 0.12, 0) * RK), int((h[2] + 0.06) * RK)
            t_ = np.arange(a, min(b, T)) / RK
            tr["tips"][a:b, k, 1] += dv * quint(np.minimum((t_ - h[1] + 0.12) / 0.10, (h[2] + 0.06 - t_) / 0.06))
        for i in range(T):
            ql, _ = L.lm(
                np.r_[arm[i] + (ql[:7] - arm[max(i - 1, 0)]), ql[7:]],
                res(i),
                6 if i else 40,
                wq=wq,
                qr=np.r_[arm[i], L.rest[7:]],
                ws=0.0006,
                qp=np.r_[arm[i] + (ql[:7] - arm[max(i - 1, 0)]), ql[7:]],
            )
            rr = np.r_[armr[i], RSEED[4:]]
            qr, _ = R.lm(
                np.r_[armr[i] + (qr[:4] - armr[max(i - 1, 0)]), qr[4:]],
                right_res(tr["pick"][i], wa=cf["wa"], wf=cf["wa"] / 4),
                60 if i == 0 else 6,
                wq=np.r_[np.full(4, cf["wsr"]), np.full(3, 0.0004)],
                qr=rr,
                ws=0.0002,
                qp=np.r_[rr[:4], qr[4:]],
            )
            b = R.bid["index"]
            eR[i] = 1e3 * np.linalg.norm(R.d.xpos[b] + R.d.xmat[b].reshape(3, 3) @ PTIP - R.o - R.R @ tr["pick"][i])
            Q[i] = np.r_[ql, qr, self.rq]
        if cf["smoothr3"] > 0:
            Q[:, nl : nl + 7] = gaussian_filter1d(Q[:, nl : nl + 7], cf["smoothr3"] * RK, axis=0, mode="nearest")
        # pass 3: the arm follows a smooth path exactly, only the fingers are solved again
        a3 = gaussian_filter1d(Q[:, :7], cf["smooth3"] * RK, axis=0, mode="nearest")
        wq = np.r_[np.full(7, 20.0), np.full(nl - 7, 0.0015)]
        ql = Q[0, :nl].copy()
        for i in range(T):
            q0 = np.r_[a3[i], ql[7:]]
            ql, _ = L.lm(q0, res(i), 6, wq=wq, qr=np.r_[a3[i], L.rest[7:]], ws=0.0006, qp=q0)
            ql[:7] = a3[i]
            L.set(ql)
            Q[i, :nl] = ql
            for k, f in enumerate(F[1:]):
                eL[i, k] = 1e3 * np.linalg.norm(L.support(f, L.R[:, 2]) - L.o - L.R @ tr["tips"][i, k])
        return Q, eL, eR

    def feed(self, Q, tr, cf=CF):
        """Inverse dynamics torque of the reference and the press force, at RK Hz."""
        m = self.m
        mi = copy.copy(m)
        mi.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        di = mujoco.MjData(mi)
        T = len(Q)
        t = np.arange(T) / RK
        sp = CubicSpline(t, Q)
        V, A = sp(t, 1), sp(t, 2)
        ff = np.empty((T, len(self.names)))
        st = np.empty_like(ff)
        J = np.zeros((3, m.nv))
        n = None
        for i in range(T):
            di.qvel[:] = 0
            di.qacc[:] = 0
            di.qpos[self.qa] = Q[i]
            mujoco.mj_inverse(mi, di)
            g = di.qfrc_inverse.copy()
            di.qvel[self.va] = V[i]
            di.qacc[self.va] = A[i]
            mujoco.mj_inverse(mi, di)
            f = di.qfrc_inverse.copy()
            n = di.xmat[self.gid].reshape(3, 3)[:, 2]
            for k in range(4):
                if tr["press"][i, k] > 1e-3:
                    b = self.L.bid[F[k + 1]]
                    X = self.L.V[F[k + 1]] @ di.xmat[b].reshape(3, 3).T + di.xpos[b]
                    p = X[np.argmin(X @ n)]
                    mujoco.mj_jac(mi, di, J, None, p, b)
                    x = J.T @ (-n * cf["force"] * tr["press"][i, k] * tr["fscale"][i, k])
                    f += x
                    g += x
            ff[i], st[i] = f[self.va], g[self.va]
        return sp, ff, st

    def play(self, Q, tr, cf=CF, step=mujoco.mj_step):
        m, d = self.m, self.d
        T = len(Q)
        n = self.hz // RK
        sp, ff, st = self.feed(Q, tr, cf)
        over = float((np.abs(ff[:, self.arm]) > 0.9 * np.tile(LIM_, 2)).any(1).mean())
        V = sp(np.arange(T) / RK, 1)[:, self.fing]
        fl = m.dof_frictionloss[self.va[self.fing]]
        cmd = Q[:, self.fing] + (ff[:, self.fing] + self.kdf * V + fl * np.tanh(V / 0.2)) / self.kpf
        tt = np.arange(T) / RK
        N = T * n
        ts = np.arange(N) / self.hz
        q_ = sp(np.minimum(ts, tt[-1]))
        v_ = sp(np.minimum(ts, tt[-1]), 1)
        lo, hi = m.jnt_range[[m.joint(self.names[i]).id for i in self.fing]].T
        fi = np.array([np.interp(ts, tt, ff[:, a]) for a in self.arm]).T
        mujoco.mj_resetData(m, d)
        d.qpos[self.qa] = Q[0]
        mujoco.mj_forward(m, d)
        fr = np.empty((N, 6, NF), np.float32)
        ps = np.empty((N, 6), np.float32)
        pk = np.empty((N, 3))
        Qs = np.empty((T * 30 // RK, m.nq))
        Qa = np.empty((T, m.nq))
        con = []
        tau_max = np.zeros(14)
        clip = 0
        qa, va = self.qa[self.arm], self.va[self.arm]
        KP2, KD2, LM = np.tile(KP_, 2), np.tile(KD_, 2), np.tile(LIM_, 2)
        err = np.zeros(N)
        for i in range(N):
            if i % n == 0:
                Qa[i // n] = d.qpos
                con.append([(c.geom1, c.geom2, -c.dist) for c in d.contact])
            if i % n == 0:
                j = min(i // n + 1, T - 1)
                h = i // n
                qf = d.qpos[self.qa[self.fing]]
                u = cmd[j] + cf["stiff"] * (Q[h, self.fing] - qf)
                d.ctrl[self.fa] = np.clip(u, lo - 0.5, hi + 0.5)
            if i % (self.hz // 30) == 0 and i // (self.hz // 30) < len(Qs):
                Qs[i // (self.hz // 30)] = d.qpos
            e_ = q_[i, self.arm] - d.qpos[qa]
            tau = fi[i] + KP2 * e_ + KD2 * (v_[i, self.arm] - d.qvel[va])
            u = np.clip(tau, -LM, LM)
            clip += (np.abs(tau) > LM).any()
            tau_max = np.maximum(tau_max, np.abs(u))
            d.qfrc_applied[va] = u
            step(m, d)
            fr[i], ps[i] = d.qpos[self.fr], d.qpos[self.ps]
            pk[i] = (d.geom_xpos[self.pg] - d.xpos[self.gid]) @ d.xmat[self.gid].reshape(3, 3)
            err[i] = np.abs(q_[i, self.arm] - d.qpos[qa]).max()
        return dict(
            fr=fr,
            ps=ps,
            pk=pk,
            Q=Qs,
            Qa=Qa,
            con=con,
            tau_max=tau_max.round(1).tolist(),
            clipped=clip / N,
            over=over,
            ff=ff,
            track_deg=float(np.degrees(np.percentile(err, 99))),
            warn=[int(w.number) for w in d.warning],
        )


def hear(L, hz=HZ, vmin=CF["vmin"], full=False):
    """Every pick crossing becomes a sound, a dead note or nothing. A string gives the pitch of its highest fret held down with >= 0.9 N; touched but not held down = dead."""
    fr, ps, pk = L["fr"], L["ps"], L["pk"]
    N = len(ps)
    held = fr >= 0.9 * ACTION
    touch = (fr > 1e-4).any(2)
    fret = np.where(held.any(2), NF - np.argmax(held[:, :, ::-1], 2), np.where(touch, -1, 0))
    V = np.gradient(pk[:, 1]) * hz
    raw = []
    for s in range(6):
        x = pk[:, 1] - sv(s, PICK_U)
        c = np.flatnonzero(np.sign(x[1:]) != np.sign(x[:-1])) + 1
        last = -1e9
        for i in c:
            if ps[max(i - 5, 0) : i + 6, s].max() < 3e-4:
                continue  # passed above the string
            if abs(V[i]) < vmin or i - last < 0.02 * hz:
                continue
            last = i
            raw.append([i, s, abs(V[i]), fret[i, s]])
    raw.sort()
    ev, dead = [], []
    for j, (i, s, v, f) in enumerate(raw):
        nx = next((k[0] for k in raw[j + 1 :] if k[1] == s), N)
        ch = np.flatnonzero(fret[i:nx, s] != f)
        e = i + (ch[0] if len(ch) else nx - i)
        e = min(e, i + 4 * hz)
        if f < 0 or e - i < 0.05 * hz:
            dead.append((i / hz, s, int(f)))
            continue
        ev.append((OPEN[s] + int(f), i / hz, e / hz, float(np.clip(0.35 + 0.9 * v, 0, 1)), s, int(f)))
    return (ev, dead, raw) if full else (ev, dead)


def match(want, got, tol):
    """One-to-one: same pitch, onset within tol; every heard note is used at most once."""
    used = set()
    hit = []
    for i, w in enumerate(want):
        c = [
            (abs(g[1] - w[1]), j)
            for j, g in enumerate(got)
            if g[0] == w[0] and j not in used and abs(g[1] - w[1]) <= tol
        ]
        if c:
            used.add(min(c)[1])
            hit.append((i, min(c)[1]))
    return hit


def score(want, got, dead=()):
    o = dict(want=len(want), got=len(got), dead=len(dead))
    for tol in (0.05, 0.1):
        h = len(match(want, got, tol))
        o[f"hit{int(1e3 * tol)}"] = h
        o[f"f1_{int(1e3 * tol)}"] = round(2 * h / max(len(want) + len(got), 1), 4)
    return o


def play(notes, guitar=None, cf=CF, tail=1.2, step=mujoco.mj_step):
    """notes: (midi pitch, on, off, loudness) in song time. Notes the guitar cannot play stay in `want`, so they count as missed."""
    G = guitar or Guitar()
    notes = sorted((tuple(n) for n in notes), key=lambda n: (n[1], n[0]))
    fit, moved = tab.fit_range(notes)
    ev, drop, _ = tab.solve(fit)
    T = int((max(n[2] for n in fit) + LEAD + tail) * RK) // 10 * 10
    tr = trajectories(ev, fit, T, cf)
    Q, eL, eR = G.ik(tr, cf)
    L = G.play(Q, tr, cf, step)
    got, dead = hear(L)
    want = [(n[0], n[1] + LEAD, n[2] + LEAD, n[3]) for n in fit]
    s = score(want, got, dead)
    return dict(
        f1_50=s["f1_50"],
        f1_100=s["f1_100"],
        score=s,
        heard=got,
        want=want,
        Q=L["Q"],
        tab=ev,
        moved=moved,
        dropped=len(drop),
    )


def rehearse(notes, lean, cf=CF):
    """One solo run with one setting of how far a fretting finger leans away from an open neighbour string."""
    r = play(notes, cf=dict(cf, away=lean))
    return r["f1_50"], -lean
