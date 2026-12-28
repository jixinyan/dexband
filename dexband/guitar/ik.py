"""Whole-chain inverse kinematics of a fretting arm with its fingers, and of a picking arm (Levenberg-Marquardt)."""

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from ..robot import ARM
from ..robot import FINGERS as F
from .model import PTIP, frame


def hull(m, d, body):
    """Collider vertices of a body in its own frame."""
    V = []
    b = m.body(body).id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_contype[g] and m.geom_dataid[g] >= 0:
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            a = m.mesh_vertadr[m.geom_dataid[g]]
            V.append(m.mesh_vert[a : a + m.mesh_vertnum[m.geom_dataid[g]]] @ R.reshape(3, 3).T + m.geom_pos[g])
    V = np.concatenate(V)
    return V[ConvexHull(V).vertices]


FLEX = {
    "index": (0.75, 0, 1.0, 0.6),
    "middle": (0.75, 0, 1.0, 0.6),
    "ring": (0.75, 0, 1.0, 0.6),
    "pinky": (0.75, 0, 1.0, 0.6),
}
PICKHAND = {
    "index": (1.0, 0, 0.394, 0.2066),
    "middle": (1.15, 0, 1.3, 0.8),
    "ring": (1.2, 0, 1.4, 0.8),
    "pinky": (1.2, 0, 1.4, 0.8),
    "thumb": (0.95, 0.1, 0.35, 0, 0.35),
}


class Chain:
    """Levenberg-Marquardt IK over one arm (and the left fingers). Residuals are in metres or scaled to metres."""

    def __init__(self, m, side, hand=True):
        self.m, self.d, self.side = m, mujoco.MjData(m), side
        nm = [f"{side}_{a}_joint" for a in ARM]
        self.hand = [
            m.joint(j).name
            for j in range(m.njnt)
            if m.joint(j).name.startswith(side + "_") and not m.joint(j).name.endswith("_joint")
        ]
        self.names = nm + (self.hand if hand else [])
        J = [m.joint(n) for n in self.names]
        self.qa = np.array([j.qposadr[0] for j in J])
        self.va = np.array([j.dofadr[0] for j in J])
        self.lo, self.hi = np.array([j.range for j in J]).T + np.array([[0.02], [-0.02]]) * 1.0
        self.V = {f: hull(m, self.d, f"{side}_{f}_DP") for f in F}
        self.bid = {f: m.body(f"{side}_{f}_DP").id for f in F}
        self.torso = m.body("torso_link").id
        self.near = [
            g
            for g in range(m.ngeom)
            if m.geom_contype[g]
            and any(
                m.body(m.geom_bodyid[g]).name == f"{side}_{b}"
                for b in (
                    "thumb_DP",
                    "thumb_PP",
                    "thumb_MC",
                    "hand_C_MC",
                    "pinky_MC",
                    "index_PP",
                    "middle_PP",
                    "ring_PP",
                    "pinky_PP",
                )
            )
        ]
        self.neck = next((g for g in range(m.ngeom) if m.geom(g).name == "gt_neckall"), None)
        gl = lambda b: [
            g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name == f"{side}_{b}"
        ]
        self.pairs = [
            (a, b)
            for f, h in zip(F[1:], F[2:])
            for x, y in (
                ("PP", "PP"),
                ("PP", "MP"),
                ("MP", "PP"),
                ("MP", "MP"),
                ("MP", "DP"),
                ("DP", "MP"),
                ("DP", "DP"),
            )
            for a in gl(f"{f}_{x}")
            for b in gl(f"{h}_{y}")
        ]
        self.rest = np.zeros(len(self.names))
        y = 1 if side == "left" else -1
        self.rest[:7] = [0, 0.35 * y, 0, 0, 0, 0, 0]
        for i, n in enumerate(self.names[7:]):
            f, j = n.removeprefix(side + "_").split("_", 1)
            T = {"MCP_FE": 0, "MCP_AA": 1, "PIP": 2, "DIP": 3}
            self.rest[7 + i] = (
                FLEX[f][T[j]]
                if f in FLEX and j in T
                else {"thumb_CMC_FE": 0.3, "thumb_MCP_FE": 0.2, "thumb_IP": 0.2}.get(f"{f}_{j}", 0)
            )

    def guitar(self, P):
        mujoco.mj_kinematics(self.m, self.d)
        R, o = frame(P)
        Rt = self.d.xmat[self.torso].reshape(3, 3)
        self.R, self.o = Rt @ R, self.d.xpos[self.torso] + Rt @ o
        return self

    def set(self, q):
        self.d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, self.d)

    def support(self, f, n):
        """The point of the fingertip that meets the board first (soft average of the lowest collider points), world frame."""
        b = self.bid[f]
        X = self.V[f] @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b]
        h = -X @ n
        w = np.exp((h - h.max()) / 2e-4)
        return (w[:, None] * X).sum(0) / w.sum()

    def lm(self, q, res, n=20, tol=1e-5, wq=0.0015, qr=None, ws=0.0, qp=None):
        """res(self) -> (residual, jacobian over self.va) at the current state."""
        qr = self.rest if qr is None else qr
        N = len(q)
        lam = 1e-4
        wq = np.broadcast_to(wq, N)

        def full(q):
            self.set(q)
            mujoco.mj_comPos(self.m, self.d)
            e, J = res(self)
            E = [e, wq * (q - qr)]
            A = [J, np.diag(wq)]
            if qp is not None:
                E.append(ws * (q - qp))
                A.append(ws * np.eye(N))
            return np.concatenate(E), np.concatenate(A)

        e, J = full(q)
        c = e @ e
        for it in range(n):
            g = J.T @ e
            free = ~(((q <= self.lo + 1e-9) & (g > 0)) | ((q >= self.hi - 1e-9) & (g < 0)))
            H = J.T @ J
            ok = False
            for _ in range(8):
                s = np.zeros(N)
                f = np.flatnonzero(free)
                s[f] = -np.linalg.solve(H[np.ix_(f, f)] + lam * np.diag(np.maximum(np.diag(H)[f], 1e-5)), g[f])
                s *= min(1, 0.4 / max(np.abs(s).max(), 1e-9))
                q2 = np.clip(q + s, self.lo, self.hi)
                e2, J2 = full(q2)
                c2 = e2 @ e2
                if c2 < c:
                    ok = True
                    break
                lam *= 6
            if not ok:
                break
            done = np.abs(q2 - q).max() < tol or c - c2 < 1e-6 * c
            q, e, J, c = q2, e2, J2, c2
            lam = max(lam / 6, 1e-7)
            if done:
                break
        self.set(q)
        return q, c

    def jac(self, p, b):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, p, b)
        return jp[:, self.va], jr[:, self.va]


def clear_res(c, margin=0.004, w=1.0):
    """Keep thumb, palm and finger bases out of the neck."""
    E, A = [], []
    ft = np.empty(6)
    for g in c.near:
        x = mujoco.mj_geomDistance(c.m, c.d, g, c.neck, margin + 0.03, ft)
        if x >= margin:
            continue
        a, b = ft[:3], ft[3:]
        n = (a - b) / (np.linalg.norm(a - b) + 1e-9) * np.sign(x if x else 1)
        jp, _ = c.jac(a, c.m.geom_bodyid[g])
        E.append(w * (x - margin))
        A.append(w * n @ jp)
    return np.array(E), np.array(A).reshape(len(E), len(c.va))


def finger_res(c, margin=0.0012, w=0.5):
    """Keep neighbouring fingers from pushing into each other."""
    E, A = [], []
    ft = np.empty(6)
    X, r = c.d.geom_xpos, c.m.geom_rbound
    for g, h in c.pairs:
        d = X[g] - X[h]
        if d @ d > (r[g] + r[h] + margin) ** 2:
            continue
        x = mujoco.mj_geomDistance(c.m, c.d, g, h, margin + 0.02, ft)
        if x >= margin:
            continue
        a, b = ft[:3].copy(), ft[3:].copy()
        n = (a - b) / (np.linalg.norm(a - b) + 1e-9) * np.sign(x if x else 1)
        ja, _ = c.jac(a, c.m.geom_bodyid[g])
        jb, _ = c.jac(b, c.m.geom_bodyid[h])
        E.append(w * (x - margin))
        A.append(w * n @ (ja - jb))
    return np.array(E), np.array(A).reshape(len(E), len(c.va))


skew = lambda a: np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])


def left_res(tips, w, dirs=0.008, phi=0.95, thumb=None):
    """tips: {finger: (u, v, n) of its lowest point}, w: {finger: weight}. The distal bone should come from the high-e side at phi rad to the board."""

    def res(c):
        E, A = [], []
        want = c.R @ np.array([0, -np.cos(phi), -np.sin(phi)])
        for f, t in tips.items():
            b = c.bid[f]
            p = c.support(f, c.R[:, 2])
            jp, jr = c.jac(p, b)
            E.append(w[f] * (p - c.o - c.R @ t))
            A.append(w[f] * jp)
            a = c.d.xmat[b].reshape(3, 3)[:, 0]
            E.append(dirs * (a - want))
            A.append(-dirs * skew(a) @ jr)
        if c.neck is not None:
            e, a = clear_res(c)
            E.append(e)
            A.append(a)
            e, a = finger_res(c)
            E.append(e)
            A.append(a)
        if thumb is not None:
            b = c.bid["thumb"]
            p = c.d.xpos[b] + c.d.xmat[b].reshape(3, 3) @ [0.03, 0, 0]
            jp, _ = c.jac(p, b)
            E.append(thumb[1] * (p - c.o - c.R @ thumb[0]))
            A.append(thumb[1] * jp)
        return np.concatenate(E), np.concatenate(A)

    return res


RSEED = np.array([-1.115, -0.105, 0.217, 1.04, 1.711, 1.375, 0.357])


def right_res(tip, axis=(0.3, 0, -1), wa=0.012, fwd=(-0.9, 0.3, -0.25), wf=0.004):
    """tip: pick tip (u, v, n); axis: wanted pick direction; fwd: wanted direction of the hand (wrist to fingers), both in the guitar frame."""
    ax = np.array(axis, float)
    ax /= np.linalg.norm(ax)
    fw = np.array(fwd, float)
    fw /= np.linalg.norm(fw)

    def res(c):
        b = c.bid["index"]
        R = c.d.xmat[b].reshape(3, 3)
        p = c.d.xpos[b] + R @ PTIP
        jp, jr = c.jac(p, b)
        a = R[:, 0]
        w = c.m.body("right_wrist_yaw_link").id
        h = c.d.xmat[w].reshape(3, 3)[:, 0]
        _, jw = c.jac(c.d.xpos[w], w)
        return np.r_[p - c.o - c.R @ tip, wa * (a - c.R @ ax), wf * (h - c.R @ fw)], np.r_[
            jp, -wa * skew(a) @ jr, -wf * skew(h) @ jw
        ]

    return res
