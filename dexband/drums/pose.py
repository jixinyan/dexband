"""Strike postures. For every hand and pad: a contact posture, a strike direction in joint space and a raised posture.
For every foot: the pressed and the lifted posture. Many random starts are solved, judged and combined into one consistent set."""

import os
import pickle
import time
from multiprocessing import Pool

import mujoco
import numpy as np
from scipy.optimize import least_squares

from ..paths import need
from ..robot import ARM, LEG, LIMIT
from .scene import BK, HC, KIT_XML, PED, TH_C, TH_R, build, foot_pose, target

POSE = KIT_XML.with_name("pose.pkl")
PADS = ["snare", "tom1", "tom2", "hhc", "hho", "crash", "ride"]
UP = 0.13
ELEV = np.radians(14)


class Kin:
    def __init__(self, xml=None):
        xml = str(xml or need(KIT_XML))
        self.m = m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(m)
        self.qa = {}
        self.va = {}
        self.rng = {}
        for s in ("left", "right"):
            for k, L in (("arm", ARM), ("leg", LEG)):
                J = [m.joint(f"{s}_{a}_joint") for a in L]
                self.qa[s, k] = np.array([j.qposadr[0] for j in J])
                self.va[s, k] = np.array([j.dofadr[0] for j in J])
                self.rng[s, k] = np.array([j.range for j in J])
        self.rest = np.zeros(m.nq)
        self.rest[m.joint("pedal_kick").qposadr[0]] = TH_R
        self.rest[m.joint("pedal_hat").qposadr[0]] = TH_C
        self.rest[m.joint("beater").qposadr[0]] = BK * (TH_C - TH_R)
        self.wide = mujoco.MjModel.from_xml_path(xml)
        self.wide.geom_margin[:] = 0.006
        self.names = [m.body(b).name for b in m.geom_bodyid]

    def tip(self, side, q):
        m, d = self.m, self.d
        d.qpos[self.qa[side, "arm"]] = q
        mujoco.mj_kinematics(m, d)
        i = m.site(f"{side}_tip").id
        return d.site_xpos[i].copy(), d.xmat[m.body(f"{side}_stick").id].reshape(3, 3)[:, 2].copy()

    def jac(self, side, q):
        m, d = self.m, self.d
        d.qpos[self.qa[side, "arm"]] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, J, None, m.site(f"{side}_tip").id)
        return J[:, self.va[side, "arm"]]

    def mass(self, side, q):
        m, d = self.m, self.d
        d.qpos[self.qa[side, "arm"]] = q
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        v = self.va[side, "arm"]
        return M[np.ix_(v, v)], d.qfrc_bias[v].copy()

    def dirn(self, side, q, n):
        """Joint velocity that moves the tip at 1 m/s along n, using mostly the light joints (mass weighted), which is also how an impact deflects the arm."""
        J = self.jac(side, q)
        M, g = self.mass(side, q)
        X = np.linalg.solve(M, J.T)
        return X @ np.linalg.solve(J @ X, n), M, g

    def hits(self, q, ignore=()):
        """Body pairs closer than 6 mm (robot-robot or robot-kit), except the ignored ones."""
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.wide, d)
        mujoco.mj_comPos(self.wide, d)
        mujoco.mj_collision(self.wide, d)
        bad = {}
        for c in d.contact:
            a, b = sorted((self.names[c.geom1], self.names[c.geom2]))
            if (
                (a, b) in ignore
                or a.startswith("hat")
                and b.startswith("hat")
                or "pedal" in a + b
                or "beater" in a + b
                or a == "world"
                or b == "world"
            ):
                continue
            bad[a, b] = min(bad.get((a, b), 1), c.dist)
        return bad


K = None


def home(side):
    y = 1 if side == "left" else -1
    return np.array([-0.2, 0.25 * y, 0.0, -0.1, 0.0, 0.0, 0.0])


def solve(side, pad, q0, lift=0.0, pull=0.03, ref=None, p=None):
    pt, n = target(pad, lift, side) if p is None else p
    lo, hi = K.rng[side, "arm"].T
    ref = home(side) if ref is None else ref
    w = np.array([1, 1, 1, 0.6, 0.5, 1, 1]) * pull

    def f(q):
        t, a = K.tip(side, q)
        return np.r_[20 * (t - pt), 0.5 * (a @ n + np.sin(ELEV)), w * (q - ref)]

    r = least_squares(f, np.clip(q0, lo + 0.02, hi - 0.02), bounds=(lo + 0.01, hi - 0.01), max_nfev=60)
    r = least_squares(
        lambda q: np.r_[200 * (K.tip(side, q)[0] - pt), f(q)[3:]], r.x, bounds=(lo + 0.01, hi - 0.01), max_nfev=30
    )
    return r.x, np.linalg.norm(K.tip(side, r.x)[0] - pt)


def raised(side, q, n, s, up=UP, k=12):
    lo, hi = K.rng[side, "arm"].T
    for _ in range(k):
        s = K.dirn(side, q, n)[0]
        q = np.clip(q + s * up / k, lo + 0.01, hi - 0.01)
    return q


def judge(side, pad, q):
    """Cost of a posture: torque needed for a 40 m/s2 tip acceleration, joint margin, distance from home, clearance at contact and raised."""
    pt, n = target(pad, 0.0, side)
    s, M, g = K.dirn(side, q, n)
    lim = np.array([LIMIT[a] for a in ARM])
    lo, hi = K.rng[side, "arm"].T
    up = raised(side, q, n, s)
    tau = max(np.abs(g + sg * 40 * (M @ s)).__truediv__(lim).max() for sg in (1, -1))
    mar = min(np.minimum(q - lo, hi - q).min(), np.minimum(up - lo, hi - up).min())
    body = {"hhc": "hat", "hho": "hat"}.get(pad, pad)
    full = K.rest.copy()
    bad = {}
    if pad == "hho":
        full[K.m.joint("hat_slide").qposadr[0]] = HC * (TH_R - TH_C)
    full[K.qa["left", "leg"]], full[K.qa["right", "leg"]] = LEGQ
    other = "right" if side == "left" else "left"
    full[K.qa[other, "arm"]] = [0, 1.2 * (1 if other == "left" else -1), 0, 0, 0, 0, 0]
    for x in (q, (q + up) / 2, up):
        full[K.qa[side, "arm"]] = x
        for k, v in K.hits(full, {tuple(sorted((body, f"{side}_stick")))}).items():
            if any(z.startswith(side) for z in k) and not any(z.startswith(other) for z in k) and v < bad.get(k, 1):
                bad[k] = v
    lift = K.tip(side, up)[0] - pt
    return dict(
        q=q,
        s=s,
        up=up,
        tau=tau,
        margin=mar,
        bad=bad,
        side_drift=np.linalg.norm(lift - n * (lift @ n)),
        cost=tau
        + 0.3 * np.linalg.norm(q - home(side))
        + 3 * max(0.15 - mar, 0)
        + 40 * sum(max(0.012 - v, 0) for v in bad.values()),
    )


def leg(side, ped, th, q0=None):
    y = 1 if side == "left" else -1
    lo, hi = K.rng[side, "leg"].T
    b = K.m.body(f"{side}_ankle_roll_link").id
    pt, Rt = foot_pose(ped, th)

    def f(q):
        K.d.qpos[K.qa[side, "leg"]] = q
        mujoco.mj_kinematics(K.m, K.d)
        R = K.d.xmat[b].reshape(3, 3)
        return np.r_[10 * (K.d.xpos[b] - pt), 0.5 * (R - Rt).ravel()]

    best = min(
        (
            least_squares(f, np.clip(g, lo + 0.01, hi - 0.01), bounds=(lo, hi))
            for g in ([q0] if q0 is not None else [[-1.3, 0.3 * y, yw, 1.3, 0, 0] for yw in (-0.4, 0, 0.4)])
        ),
        key=lambda r: r.cost,
    )
    return best.x, best.cost


def init(legq):
    global K, LEGQ
    K = Kin()
    LEGQ = legq


def one(a):
    side, pad, q0, ref = a
    q, e = solve(side, pad, q0, ref=ref)
    return side, pad, e, judge(side, pad, q)


def find(workers=None):
    workers = workers or os.cpu_count()
    t0 = time.time()
    build()
    init(None)
    L = {}
    for ped, p in PED.items():
        s = p["side"]
        c, _ = leg(s, ped, TH_C)
        r, _ = leg(s, ped, TH_R, c)
        L[ped] = dict(side=s, down=c, up=r)
    legq = (L["hat"]["down"], L["kick"]["up"])
    rnd = np.random.default_rng(0)
    P = Pool(workers, init, (legq,))
    init(legq)
    full = K.rest.copy()
    full[K.qa["left", "leg"]], full[K.qa["right", "leg"]] = legq
    for s, y in (("left", 1), ("right", -1)):
        full[K.qa[s, "arm"]] = [0, 1.2 * y, 0, 0, 0, 0, 0]
    anchor = {"left": "hhc", "right": "snare"}
    use = dict(snare=3, tom1=1, tom2=1, hhc=3, hho=2, crash=1, ride=2)
    S = {}
    A = P.map(
        one, [(s, anchor[s], home(s) + rnd.normal(0, 0.7, 7), None) for s in anchor for _ in range(200)], chunksize=4
    )
    for s in anchor:
        g = []
        for r in sorted([r for a, _, e, r in A if a == s and e < 1e-3], key=lambda r: r["cost"]):
            if all(np.linalg.norm(r["q"] - x["q"]) > 0.1 for x in g):
                g.append(r)
            if len(g) == 24:
                break
        N = 14
        R0 = P.map(
            one,
            [(s, p, r["q"] + (rnd.normal(0, 0.4, 7) if n else 0), r["q"]) for r in g for p in PADS for n in range(N)],
            chunksize=4,
        )
        tot = []
        R = []
        for i in range(len(g) * len(PADS)):
            r = g[i // len(PADS)]
            R.append(
                min(
                    R0[i * N : (i + 1) * N],
                    key=lambda x: x[3]["cost"] + 0.4 * np.linalg.norm(x[3]["q"] - r["q"]) + 50 * (x[2] > 1e-3),
                )
            )
        for i, r in enumerate(g):
            X = R[i * len(PADS) : (i + 1) * len(PADS)]
            tot.append(
                sum(use[p] * (x["cost"] + 0.4 * np.linalg.norm(x["q"] - r["q"]) + 5 * (e > 1e-3)) for _, p, e, x in X)
            )
        i = int(np.argmin(tot))
        S[s] = {p: x for _, p, e, x in R[i * len(PADS) : (i + 1) * len(PADS)]}
    pair = {}
    for a in PADS:
        for b in PADS:
            for u in ("q", "up"):
                for v in ("q", "up"):
                    full[K.qa["left", "arm"]], full[K.qa["right", "arm"]] = S["left"][a][u], S["right"][b][v]
                    pair[a, b, u, v] = min(
                        [d for (x, y), d in K.hits(full).items() if x.startswith("left") and y.startswith("right")],
                        default=1.0,
                    )
    ok = {
        (s, p): bool(min(S[s][p]["bad"].values(), default=1) > 0.002 and S[s][p]["margin"] > np.radians(8))
        for s in S
        for p in PADS
    }
    print("pads each hand can play:", {s: [p for p in PADS if ok[s, p]] for s in S})
    pickle.dump(dict(arm=S, leg=L, pair=pair, ok=ok), open(POSE, "wb"))
    print(f"drum postures found in {time.time() - t0:.0f} s")
