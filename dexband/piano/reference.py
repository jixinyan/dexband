"""The open-loop controller: LeanRetarget's motion carried by the G1 arms, as actuator targets that can be replayed in any
number of worlds. Arm target = reference + (inverse dynamics + damping + known key force) / stiffness, clipped at the motor limits."""

import copy
import pickle
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from ..keys import HINGE_X, SPRINGREF, STIFF, F, key_max
from ..paths import PIANIST_XML, need
from ..robot import ARM, KD, KP, LIMIT
from .seated import Seated

HZ = 600


def spec():
    """Seated scene with the arm PD + feed-forward + torque clip written as actuators: ctrl = q* + (KD v* + ff) / KP."""
    s = mujoco.MjSpec.from_file(str(need(PIANIST_XML)))
    for b in s.bodies:  # keys touch hands, never each other (a real piano has clearance between keys)
        if b.name.startswith("object_key_"):
            for g in b.geoms:
                if g.contype:
                    g.contype, g.conaffinity = 2, 1
    for side in ("left", "right"):
        for a in ARM:
            x = s.add_actuator(
                name=f"arm_{side}_{a}",
                target=f"{side}_{a}_joint",
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            )
            x.gainprm[0] = KP[a]
            x.biasprm[1] = -KP[a]
            x.biasprm[2] = -KD[a]
            x.forcelimited = True
            x.forcerange = [-LIMIT[a], LIMIT[a]]
    return s


def model(hz=HZ):
    m = spec().compile()
    m.opt.timestep = 1 / hz
    return m


def controls(act):
    """30 Hz commands by joint name from a LEAN action artifact; wrist joints hold xyz + wxyz."""
    z = np.load(act / "action_retarget.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def split(names, units, vals):
    out, c = {}, 0
    for n, u in zip(names.astype(str), units.astype(str)):
        w = 7 if u == "pose_wxyz" else 1
        v = vals[:, c : c + w]
        out[n.removesuffix("_ctrl")] = v.copy() if w == 7 else v[:, 0].copy()
        c += w
    return out


def reference(song):
    """Everything the open-loop controller needs, precomputed from the reference only (so it can be batched)."""
    song = Path(song)
    plan = pickle.load(open(song / "plan.pkl", "rb"))
    arr = controls(Path(open(song / "lean/action.path").read().strip()))
    ref = split(arr["reference_robot_joint_names"], arr["reference_robot_joint_units"], arr["reference_robot_q"])
    cmd = split(arr["action_names"], arr["action_units"], arr["controls"])
    S = Seated()
    m = S.m
    T = len(cmd["left_index_PIP"])
    arm, worst = S.arm_path(ref)
    t30 = np.arange(len(arm)) / 30
    sp = CubicSpline(t30, arm)
    fing = [k for k, _ in S.act]
    fq = np.array([m.joint(k).qposadr[0] for k in fing])
    fv = np.array([m.joint(k).dofadr[0] for k in fing])
    fs = CubicSpline(t30, np.c_[tuple(ref[k] for k in fing)])
    kp = np.array([S.kp[k] for k in fing])
    fr = np.array([m.jnt_range[m.joint(k).id] for k in fing])
    U = np.c_[tuple(cmd[k] for k in fing)]
    mi = copy.copy(m)
    mi.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    di = mujoco.MjData(mi)
    kmax = np.array([key_max(k) for k in range(88)])
    Jc = np.zeros((3, m.nv))
    KPa, KDa = S.KP, S.KD

    def bias(t, moving):
        di.qpos[:] = 0
        di.qvel[:] = 0
        di.qacc[:] = 0
        di.qpos[S.aq] = sp(t)
        di.qpos[fq] = fs(t)
        if moving:
            di.qvel[S.av] = sp(t, 1)
            di.qacc[S.av] = sp(t, 2)
            di.qvel[fv] = fs(t, 1)
            di.qacc[fv] = fs(t, 2)
        mujoco.mj_inverse(mi, di)
        return di.qfrc_inverse.copy()

    SUB = 5
    ctrl_f = np.empty((T, 44))
    ctrl_a = np.empty((T, SUB, 14))
    tips = np.empty((T, 10, 3))
    for i in range(T):
        j = min(i + 1, len(plan["t"]) - 1)
        key = np.zeros(m.nv)
        g = bias(min((i + 1) / 30, t30[-1]), False)
        for h, side in enumerate(("left", "right")):
            for f in range(5):
                p = S.tip(di, side, f)
                tips[i, 5 * h + f] = p
                k = plan["hands"][side]["press"][j, f]
                if k < 0:
                    continue
                th = min(plan["theta"][j, k], kmax[k])
                F_ = (
                    STIFF * (th - SPRINGREF) / max(p[0] - HINGE_X, 0.05) * min(plan["theta"][j, k] / (0.6 * kmax[k]), 1)
                )
                mujoco.mj_jac(mi, di, Jc, None, p, m.body(f"{side}_{F[f]}_fingertip").id)
                key += Jc.T @ [0, 0, -F_]
        ctrl_f[i] = np.clip(U[i] + (g[fv] + key[fv]) / kp, fr[:, 0], fr[:, 1])
        for s in range(SUB):
            t = min((i + s / SUB) / 30, t30[-1])
            tm = min((i + (s + 0.5) / SUB) / 30, t30[-1])
            ctrl_a[i, s] = sp(tm) + (KDa * sp(tm, 1) + bias(t, True)[S.av] + key[S.av]) / KPa
    order = [(int(n[0]), int(n[1]), float(n[2]), float(n[3])) for n in plan["notes"]]
    out_ = dict(
        T=T,
        arm=arm[:T].astype(np.float32),
        fing=np.stack([ref[k][:T] for k in fing], 1).astype(np.float32),
        ctrl_f=ctrl_f.astype(np.float32),
        ctrl_a=ctrl_a.astype(np.float32),
        tips=tips.astype(np.float32),
        notes=order,
        finger=np.array(plan["finger"]),
        press=np.concatenate([plan["hands"][s]["press"][:T] for s in ("left", "right")], 1).astype(np.int16),
        ptips=np.concatenate([plan["hands"][s]["tips"][:T] for s in ("left", "right")], 1).astype(np.float32),
        theta=plan["theta"][:T].astype(np.float32),
        ik=float(worst),
    )
    pickle.dump(out_, open(song / "reference.pkl", "wb"))
    return out_
