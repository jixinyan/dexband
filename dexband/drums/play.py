"""Drum notes -> which limb plays what -> stick and pedal trajectories -> torque-limited contact simulation -> the hits that sounded."""

import copy
import json
import pickle

import mido
import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from ..keys import LEAD
from ..paths import DATA, need
from ..robot import ARM, LEG
from .pose import PADS, POSE, Kin
from .scene import BK, HC, HZ, PED, TH_C, TH_R, Ry, Rz, target

TIMING = DATA / "drum_timing.json"  # shortest time each hand needs from pad to pad, measured in the same simulation
GM = {
    35: "kick",
    36: "kick",
    37: "snare",
    38: "snare",
    39: "snare",
    40: "snare",
    41: "tom2",
    43: "tom2",
    45: "tom2",
    47: "tom1",
    48: "tom1",
    50: "tom1",
    42: "hhc",
    44: "hhp",
    46: "hho",
    49: "crash",
    52: "crash",
    55: "crash",
    57: "crash",
    51: "ride",
    53: "ride",
    59: "ride",
}
C = dict(
    TABLE=1,
    LEAD=LEAD,
    GAIN=1.0,
    E=dict(snare=0.8, tom1=0.8, tom2=0.8, hhc=0.45, hho=0.4, crash=0.3, ride=0.5),
    DEEP=0.004,
    REP=9,
    STOP=0.05,
    HOR=0.25,
    VMIN=0.9,
    VMAX=2.6,
    ACC=18.0,
    H=0.13,
    KICK_V=(1.2, 2.6),
    KICK_E=0.3,
    HMIN=0.10,
    KMIN=0.085,
    VIA=1,
    LAM=0.12,
    CROSS=2.0,
    AS=34.0,
    AE=90.0,
    AW=70.0,
    T0=0.06,
    DROP=6.0,
    TH=0.35,
    TH_HAT=0.35,
    OPEN=0.008,
    MASK=0.04,
    PRE=0.0,
)
LB = {"hhc": "hat", "hho": "hat"}


def read_midi(path, t0=0.0, t1=1e9):
    """Drum notes (time, pad, velocity) of channel 10; notes of percussion that the kit does not have are returned separately."""
    t, on, off = 0.0, [], []
    for msg in mido.MidiFile(path, clip=True):
        t += msg.time
        if msg.type == "note_on" and msg.velocity and msg.channel == 9 and t0 <= t < t1:
            (on if msg.note in GM else off).append((t - t0, GM.get(msg.note, msg.note), msg.velocity))
    return tidy(on), off


def tidy(on):
    """One pad cannot sound twice within 30 ms: merge doubled notes."""
    last, res = {}, []
    for t, p, v in sorted(on):
        if p in last and t - res[last[p]][0] < 0.03:
            i = last[p]
            res[i] = (res[i][0], p, max(v, res[i][2]))
            continue
        last[p] = len(res)
        res.append((t, p, v))
    return res


class Drummer:
    def __init__(self, c=None):
        self.c = {**C, **(c or {})}
        self.K = Kin()
        self.m = self.K.m
        self.P = pickle.load(open(need(POSE), "rb"))
        m = self.m
        m.opt.timestep = 1 / HZ
        self.c["REP"] *= HZ // 900
        g = self.c["GAIN"]
        m.actuator_gainprm[:, 0] *= g
        m.actuator_biasprm[:, 1] *= g
        m.actuator_biasprm[:, 2] *= np.sqrt(g)
        self.aq = np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
        self.av = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
        self.kp = m.actuator_gainprm[:, 0].copy()
        self.kd = -m.actuator_biasprm[:, 2].copy()
        self.lim = m.actuator_forcerange[:, 1].copy()
        self.col = {
            (s, k): np.array([m.actuator(f"{s}_{a}").id for a in L])
            for s in ("left", "right")
            for k, L in (("arm", ARM), ("leg", LEG))
        }
        A = self.P["arm"]
        self.need = {}
        acc = np.array([self.c["AS"]] * 3 + [self.c["AE"]] + [self.c["AW"]] * 3)
        for s in A:
            for a in PADS:
                for b in PADS:
                    self.need[s, a, b] = (
                        max(
                            self.c["HMIN"],
                            self.c["T0"] + 2 * np.sqrt(np.abs(A[s][a]["up"] - A[s][b]["up"]) / acc).max(),
                        )
                        if LB.get(a, a) != LB.get(b, b)
                        else self.c["HMIN"]
                    )
        self.ypad = {p: target(p)[0][1] for p in PADS}
        if self.c["TABLE"] and TIMING.exists():
            for k, v in json.loads(TIMING.read_text()).items():
                self.need[tuple(k.split("|"))] = v

    # ---- which limb plays what
    def assign(self, notes, beam=300):
        """Beam search over left/right hand for every stick note; feet get kick and hi-hat pedal.  Notes nobody can reach in time are dropped (they still count as wanted)."""
        c = self.c
        kick, drop = [], []
        for n in [n for n in notes if n[1] == "kick"]:
            if kick and n[0] - kick[-1][0] < c["KMIN"]:
                drop.append(n)
            else:
                kick.append(n)
        H = [n for n in notes if n[1] not in ("kick", "hhp")]
        G = []
        for n in H:
            if G and n[0] - G[-1][0][0] < 0.03:
                G[-1].append(n)
            else:
                G.append([n])
        ok, pair, need = self.P["ok"], self.P["pair"], self.need
        B = [(0.0, ("hhc", -9.0), ("snare", -9.0), None)]
        for g in G:
            N = {}
            opts = []
            for i in range(-1, len(g)):
                for j in range(-1, len(g)):
                    if (
                        (i == j and i >= 0)
                        or (i >= 0 and not ok["left", g[i][1]])
                        or (j >= 0 and not ok["right", g[j][1]])
                    ):
                        continue
                    opts.append((i, j, c["DROP"] * sum(0.6 + n[2] / 127 for k, n in enumerate(g) if k not in (i, j))))
            for cost, L, R, back in B:
                for i, j, base in opts:
                    x = cost + base
                    bad = False
                    new = []
                    for s, k, (p0, t0) in (("left", i, L), ("right", j, R)):
                        if k < 0:
                            new.append((p0, t0))
                            continue
                        t, p, _ = g[k]
                        dt = t - t0
                        nd = need[s, p0, p]
                        if dt < nd:
                            bad = True
                            break
                        x += (
                            0.25 * max(0, 1.6 * nd - dt) / nd
                            + 0.12 * np.linalg.norm(self.P["arm"][s][p]["q"] - self.P["arm"][s][p0]["q"])
                            + 0.5 * max(0, 0.18 - dt) / 0.18
                        )
                        new.append((p, t))
                    if bad:
                        continue
                    if i >= 0 or j >= 0:
                        u, v = ("q" if i >= 0 else "up"), ("q" if j >= 0 else "up")
                        d = pair[new[0][0], new[1][0], u, v]
                        if d < 1:
                            x += 3.0 if d > 0.004 else 12.0
                        x += c["CROSS"] * (
                            self.ypad[new[0][0]] < self.ypad[new[1][0]] - 0.05
                        )  # crossed arms: the sticks can meet on the way
                    key = (new[0], new[1])
                    if key not in N or x < N[key][0]:
                        N[key] = (x, new[0], new[1], (back, i, j))
            B = sorted(N.values(), key=lambda z: z[0])[:beam]
        b = B[0][3]
        hands = {"left": [], "right": []}
        for g in reversed(G):
            back, i, j = b
            b = back
            if i >= 0:
                hands["left"].append(g[i])
            if j >= 0:
                hands["right"].append(g[j])
            drop += [n for k, n in enumerate(g) if k not in (i, j)]
        return dict(
            left=hands["left"][::-1], right=hands["right"][::-1], kick=kick, hat=self.pedal(notes), drop=sorted(drop)
        )

    def pedal(self, notes):
        """Left-foot moves (start, end, goal, kind).  A move never starts before the stick note that precedes it has sounded, so that note keeps its open or closed sound."""
        E = []
        up = False
        prev = -9.0
        hat = [n for n in notes if n[1] in ("hhc", "hho", "hhp")]
        for i, (t, p, v) in enumerate(hat):
            if p == "hho" and not up:
                a = max(t - 0.15, prev + 0.012)
                E.append((a, max(min(a + 0.11, t - 0.02), a + 0.05), "open", 1.0))
                up = True
            elif p == "hhc" and up:
                a = max(t - 0.18, prev + 0.02)
                E.append((a, max(min(a + 0.15, t - 0.02), a + 0.05), "shut", 0.0))
                up = False
            elif p == "hhp":
                if not up:
                    a = max(t - 0.24, prev + 0.012)
                    w = t - a
                    E.append((a, a + 0.55 * w, "open", min(1.0, 5.5 * 0.45 * w / 2 / (TH_R - TH_C) * 1.3)))
                E.append((max(t - 0.09, E[-1][1] if E else t - 0.09), t, "chick", 0.0))
                up = False
            if up and (i + 1 == len(hat) or hat[i + 1][0] - t > 1.2):
                E.append((t + 0.65, t + 0.8, "shut", 0.0))
                up = False
            prev = t
        return E

    # ---- trajectories: pieces of cubic splines, velocity jumps at every hit
    def speed(self, vel):
        return self.c["VMIN"] + (self.c["VMAX"] - self.c["VMIN"]) * vel / 127

    def arm_ref(self, s, hits, T):
        c = self.c
        A = self.P["arm"][s]
        home = "hhc" if s == "left" else "snare"
        pieces = []

        def piece(ts, qs, v0, v1):
            pieces.append(CubicSpline(np.array(ts), np.array(qs), bc_type=((1, v0), (1, v1))))

        z = np.zeros(7)
        H = []
        for i, (t, p, vel) in enumerate(hits):
            gap = min(t - hits[i - 1][0] if i else 9, hits[i + 1][0] - t if i + 1 < len(hits) else 9)
            e = c["E"][p]
            v = min(self.speed(vel), c["ACC"] * gap / (1 + e))
            H.append((t + c["DEEP"] / v, {**A[p], "q": A[p]["q"] - c["DEEP"] * A[p]["s"], "p": p, "e": e}, v))
        if not H:
            piece([0, T], [A[home]["up"]] * 2, z, z)
            return pieces
        t0, a, v = H[0]
        td = 2 * c["H"] / v
        tr = t0 - td
        if tr > 0.02:
            piece([0, tr], [a["up"]] * 2, z, z)
        piece([max(tr, 0), t0], [a["up"], a["q"]], z, -v * a["s"])
        for (t0, a, v0), (t1, b, v1) in zip(H, H[1:]):
            D = t1 - t0
            e = a["e"]
            tu, td = min(2 * c["H"] / (e * v0), 0.3), 2 * c["H"] / v1
            same = a["p"] == b["p"]
            mv = 0 if same else self.need[s, a["p"], b["p"]] - c["T0"]
            if D > tu + td + mv:
                piece([t0, t0 + tu], [a["q"], a["up"]], e * v0 * a["s"], z)
                (piece([t0 + tu, t1 - td], [a["up"], b["up"]], z, z) if t1 - td - t0 - tu > 1e-3 else None)
                piece([t1 - td, t1], [b["up"], b["q"]], z, -v1 * b["s"])
            elif same:
                piece([t0, t1], [a["q"], b["q"]], e * v0 * a["s"], -v1 * b["s"])
            else:  # hurry: one via point above the middle, reached sooner when the approach is higher
                f = min(1.0, D / (tu + td))
                lam = c["LAM"]
                if c["VIA"] == 2:
                    ta, tb = t0 + 0.38 * D, t1 - 0.38 * D
                    h = lambda k, g: k["q"] + g * (k["up"] - k["q"])
                    g = min(1.0, f + 0.25)
                    A1, B1 = h(a, g), h(b, g)
                    piece(
                        [t0, ta, tb, t1],
                        [a["q"], A1 + lam * (B1 - A1), B1 + lam * (A1 - B1), b["q"]],
                        e * v0 * a["s"],
                        -v1 * b["s"],
                    )
                    continue
                tm = t0 + D * tu / (tu + td)
                mid = lambda k: k["q"] + f * (k["up"] - k["q"])
                piece([t0, tm, t1], [a["q"], 0.5 * (mid(a) + mid(b)), b["q"]], e * v0 * a["s"], -v1 * b["s"])
        t0, a, v = H[-1]
        e = a["e"]
        tu = min(2 * c["H"] / (e * v), 0.3)
        piece([t0, t0 + tu], [a["q"], a["up"]], e * v * a["s"], z)
        piece([t0 + tu, max(T, t0 + tu + 0.1)], [a["up"]] * 2, z, z)
        return pieces

    def foot_ref(self, which, plan, T):
        """Board angle over time as cubic pieces; pressed = TH_C, lifted = TH_R."""
        c = self.c
        P = []
        up, dn = TH_R, TH_C
        piece = lambda ts, qs, v0, v1: P.append(CubicSpline(np.array(ts), np.array(qs), bc_type=((1, v0), (1, v1))))
        if which == "kick":
            H = []
            r = BK * 0.12
            for i, (t, _, vel) in enumerate(plan["kick"]):
                gap = min(
                    t - plan["kick"][i - 1][0] if i else 9,
                    plan["kick"][i + 1][0] - t if i + 1 < len(plan["kick"]) else 9,
                )
                v = c["KICK_V"][0] + (c["KICK_V"][1] - c["KICK_V"][0]) * vel / 127
                H.append((t, min(v, r * 60.0 * gap / 1.3) / r))
            if not H:
                piece([0, T], [up, up], 0, 0)
                return P
            t0, w = H[0]
            td = 2 * (up - dn) / w
            tr = max(t0 - td, 0)
            if tr > 0.02:
                piece([0, tr], [up, up], 0, 0)
            piece([tr, t0], [up, dn], 0, -w)
            e = c["KICK_E"]
            for (t0, w0), (t1, w1) in zip(H, H[1:]):
                D = t1 - t0
                tu, td = 0.16, 2 * (up - dn) / w1
                if D > tu + td:
                    piece([t0, t0 + tu], [dn, up], e * w0, 0)
                    (piece([t0 + tu, t1 - td], [up, up], 0, 0) if D - tu - td > 1e-3 else None)
                    piece([t1 - td, t1], [up, dn], 0, -w1)
                else:
                    f = D / (tu + td)
                    piece([t0, t0 + 0.5 * D, t1], [dn, dn + f * (up - dn), dn], e * w0, -w1)
            t0, w = H[-1]
            piece([t0, t0 + 0.16], [dn, up], e * w, 0)
            piece([t0 + 0.16, max(T, t0 + 0.3)], [up, up], 0, 0)
            return P
        t, x = 0.0, dn
        for ts, te, kind, h in plan["hat"]:
            goal = dn + h * (up - dn)
            ts = max(ts, t + 1e-3)
            te = max(te, ts + 0.03)
            ve = -5.5 if kind == "chick" else 0.0
            piece([t, ts], [x, x], 0, 0)
            piece([ts, te], [x, goal], 0, ve)
            t, x = te, goal
        piece([t, max(T, t + 0.1)], [x, x], 0, 0)
        return P

    @staticmethod
    def sample(pieces, t):
        """Position, velocity, acceleration; at a hit the later piece wins."""
        st = np.array([p.x[0] for p in pieces])
        k = np.clip(np.searchsorted(st, t, side="right") - 1, 0, len(pieces) - 1)
        n = np.shape(pieces[0](0.0))[0] if np.ndim(pieces[0](0.0)) else 1
        o = np.zeros((3, len(t), n))
        for i in np.unique(k):
            w = k == i
            tt = np.minimum(t[w], pieces[i].x[-1])
            for d in range(3):
                o[d, w] = pieces[i](tt, d).reshape(w.sum(), n)
        return o

    def reference(self, plan, T):
        """Tables at the physics rate: joint reference and actuator command = position target + (KD v + inverse dynamics + pedal load) / KP."""
        m = self.m
        n = int(round(T * HZ))
        t = np.arange(n) / HZ
        q, v, a = (np.zeros((n, m.nu)) for _ in range(3))
        th = {}
        for s in ("left", "right"):
            c = self.col[s, "arm"]
            q[:, c], v[:, c], a[:, c] = self.sample(self.arm_ref(s, plan[s], T), t)
        for w in ("kick", "hat"):
            L = self.P["leg"][w]
            c = self.col[L["side"], "leg"]
            x, xd, xdd = self.sample(self.foot_ref(w, plan, T), t)
            th[w] = (x[:, 0], xd[:, 0], xdd[:, 0])
            g = (L["up"] - L["down"]) / (TH_R - TH_C)
            q[:, c] = L["down"] + (x - TH_C) * g
            v[:, c] = xd * g
            a[:, c] = xdd * g
        mi = copy.copy(m)
        mi.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        di = mujoco.MjData(mi)
        ff = np.empty((n, m.nu))
        J = np.zeros((3, m.nv))
        for i in range(n):
            di.qpos[self.aq] = q[i]
            di.qvel[self.av] = v[i]
            di.qacc[:] = 0
            di.qacc[self.av] = a[i]
            mujoco.mj_inverse(mi, di)
            f = di.qfrc_inverse.copy()
            mujoco.mj_comPos(mi, di)
            for w in th:
                x, _, xdd = (z[i] for z in th[w])
                load = 5 * (TH_R + 0.3 - x) - (0.0185 if w == "kick" else 0.008) * xdd
                load += 0.45 * 9.81 * HC if w == "hat" else 0.0
                if load <= 0:
                    continue
                Rt = Rz(PED[w]["yaw"]) @ Ry(-x)
                p = np.array([*PED[w]["at"], 0.02]) + Rt @ [0.15, 0, 0.008]
                mujoco.mj_jac(mi, di, J, None, p, m.body(f"{PED[w]['side']}_ankle_roll_link").id)
                f += J.T @ (-Rt[:, 2] * load / 0.15)
            ff[i] = f[self.av]
        return dict(q=q, v=v, a=a, ff=ff, U=q + (self.kd * v + ff) / self.kp, th=th, plan=plan)

    # ---- physics
    def simulate(self, ref, step=mujoco.mj_step, fps=30):
        """Play the tables; a hit = first contact of a stick, beater or the closing top hat with approach speed above the threshold."""
        m = self.m
        d = mujoco.MjData(m)
        c = self.c
        n = len(ref["U"])
        nu = self.m.nu
        for k in range(self.m.njnt):
            d.qpos[m.joint(self.m.joint(k).name).qposadr[0]] = self.K.rest[self.m.jnt_qposadr[k]]
        d.qpos[self.aq] = ref["q"][0]
        mujoco.mj_forward(m, d)
        gn = [m.geom(g).name for g in range(m.ngeom)]
        bn = [m.body(b).name for b in m.geom_bodyid]
        pad = {g: gn[g][4:] for g in range(m.ngeom) if gn[g].startswith("pad_")}
        stick = {g: gn[g].split("_")[0] for g in range(m.ngeom) if gn[g].endswith(("_tip", "_shaft"))}
        beater = m.geom("beater").id
        bottom = m.geom("hat_bottom").id
        hs = m.joint("hat_slide")
        hq, hv = hs.qposadr[0], hs.dofadr[0]
        pv = m.joint("pedal_hat").dofadr[0]
        when = {}
        arms = [(self.col[x, "arm"], np.array([h[0] for h in ref["plan"][x]] + [1e9])) for x in ("left", "right")]
        poly = [None, None]
        Mf = np.zeros((m.nv, m.nv))
        last = {}
        hits = []
        bad = {}
        Q = []
        tau = np.empty((n, nu))
        err = np.empty((n, nu))
        Jp = np.zeros((3, m.nv))
        Jq = np.zeros((3, m.nv))
        quiet = []
        for i in range(n):
            if i % (HZ // fps) == 0:
                Q.append(d.qpos.copy())
            if c["REP"]:
                now = i / HZ
                add = np.zeros(nu)
                for x, (col, ht) in enumerate(arms):
                    left_ = (
                        ht[np.searchsorted(ht, now - 0.012)] - now
                    )  # time to the next stroke; within 12 ms after a stroke the impact is still going on
                    if (
                        i % c["REP"] == 0 and left_ > c["STOP"]
                    ):  # steer the measured state back to the plan exactly at the next stroke
                        qa, va = self.aq[col], self.av[col]
                        e0, e1 = d.qpos[qa] - ref["q"][i, col], d.qvel[va] - ref["v"][i, col]
                        Th = min(left_, c["HOR"])
                        mujoco.mj_fullM(m, d, Mf)
                        poly[x] = (
                            i,
                            Th,
                            e0,
                            e1,
                            -(3 * e0 + 2 * Th * e1) / Th**2,
                            (2 * e0 + Th * e1) / Th**3,
                            Mf[np.ix_(va, va)].copy(),
                        )
                    if poly[x] is not None:
                        i0, Th, e0, e1, b2, b3, Ma = poly[x]
                        s_ = (i - i0) / HZ
                        if s_ < Th:
                            add[col] = (
                                e0
                                + e1 * s_
                                + b2 * s_**2
                                + b3 * s_**3
                                + (self.kd[col] * (e1 + 2 * b2 * s_ + 3 * b3 * s_**2) + Ma @ (2 * b2 + 6 * b3 * s_))
                                / self.kp[col]
                            )
            else:
                add = 0.0
            err[i] = ref["q"][i] - d.qpos[self.aq]
            d.ctrl[:nu] = add + ref["U"][i]
            v0 = d.qvel.copy()
            q0 = d.qpos.copy()
            step(m, d)
            tau[i] = d.actuator_force[:nu]
            t = i / HZ
            for k in range(d.ncon):
                g1, g2 = d.contact.geom[k]
                key = None
                if g1 in pad or g2 in pad:
                    p, o = (g1, g2) if g1 in pad else (g2, g1)
                    name = pad[p]
                    who = stick.get(o) or ("beater" if o == beater else None)
                    if who and (name == "kick") == (who == "beater"):
                        key = (name, who)
                    elif name == "hat" and o == bottom:
                        key = ("hhp", "foot")
                if key:
                    new = i - last.get(key, -(10**6)) > 2
                    last[key] = i
                    if not new:
                        continue
                    if key[0] == "hhp":
                        sp = min(
                            -v0[hv], -HC * v0[pv]
                        )  # the foot itself must be closing the hats; a stick blow pressing them together is not a pedal note
                    else:
                        pos = d.contact.pos[k]
                        nrm = d.contact.frame[k][:3]
                        mujoco.mj_jac(m, d, Jp, None, pos, m.geom_bodyid[o])
                        mujoco.mj_jac(m, d, Jq, None, pos, m.geom_bodyid[p])
                        sp = abs(nrm @ ((Jp - Jq) @ v0))
                        ax = d.geom_xmat[p].reshape(3, 3)[:, 2]
                        if abs(nrm @ ax) < 0.7:
                            bad[f"{key[1]} rim {name}"] = bad.get(f"{key[1]} rim {name}", 0) + 1
                            continue
                    nm = key[0] if key[0] != "hat" else ("hho" if q0[hq] > c["OPEN"] else "hhc")
                    th = c["TH_HAT"] if nm == "hhp" else c["TH"]
                    if sp < th:
                        quiet.append((t, nm, sp))
                        continue
                    if any(h[1] == nm and t - h[0] < c["MASK"] for h in hits[-6:]):
                        continue
                    hits.append((t, nm, float(min(sp / 3.0, 1.0)), key[1], float(sp)))
                elif d.contact.dist[k] < 0:
                    a, b = sorted((bn[g1], bn[g2]))
                    if ("ankle" in a + b and "pedal" in a + b) or a == "world" and "ankle" in b:
                        continue
                    bad[f"{a}~{b}"] = bad.get(f"{a}~{b}", 0) + 1
                    when.setdefault(f"{a}~{b}", []).append(round(t, 3))
        self.d = d
        return dict(
            hits=hits,
            Q=np.array(Q),
            tau=tau,
            err=err,
            bad=bad,
            quiet=quiet,
            when=when,
            warn=[int(w.number) for w in d.warning],
        )


def match(want, got, tol):
    """One-to-one matching per pad in time order.  want, got: (time, pad, ...)."""
    ok, off = [], []
    for p in {w[1] for w in want} | {g[1] for g in got}:
        W = [i for i, w in enumerate(want) if w[1] == p]
        G = [i for i, g in enumerate(got) if g[1] == p]
        i = j = 0
        while i < len(W) and j < len(G):
            dt = got[G[j]][0] - want[W[i]][0]
            if abs(dt) <= tol:
                ok.append((W[i], G[j]))
                off.append(dt)
                i += 1
                j += 1
            elif dt < 0:
                j += 1
            else:
                i += 1
    return ok, off


def score(want, got, tol):
    ok, off = match(want, got, tol)
    n = len(ok)
    return dict(
        F1=2 * n / max(len(want) + len(got), 1),
        P=n / max(len(got), 1),
        R=n / max(len(want), 1),
        hit=n,
        wanted=len(want),
        played=len(got),
        onset_ms=float(1e3 * np.median(np.abs(off))) if off else None,
        bias_ms=float(1e3 * np.median(off)) if off else None,
    )


def play(notes, seconds, step=mujoco.mj_step):
    """notes: (time, pad, velocity) in song time. Events come back in robot time, LEAD later."""
    D = Drummer()
    want = [(t + D.c["LEAD"], p, v) for t, p, v in notes]
    plan = D.assign(want)
    ref = D.reference(plan, np.ceil((seconds + D.c["LEAD"] + 0.5) * 30) / 30)
    r = D.simulate(ref, step)
    r.update(want=want, plan=plan, f1_50=score(want, r["hits"], 0.05)["F1"], f1_100=score(want, r["hits"], 0.1)["F1"])
    r.update(hits50=score(want, r["hits"], 0.05), dropped=len(plan["drop"]))
    return r
