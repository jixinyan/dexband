"""Compute dexband/data/rest_pose.json: each Sharpa hand relaxed with its five fingertips on five neighbouring white keys.
python scripts/rest_pose.py third_party/lean-retarget/examples/oakink2_test_tubes/robot/robot.xml dexband/data/rest_pose.json"""

import json
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

m = mujoco.MjModel.from_xml_path(sys.argv[1])
d = mujoco.MjData(m)
F = ["thumb", "index", "middle", "ring", "pinky"]
PITCH = 0.0235  # distance between white keys, m
sites = [m.site(i).name for i in range(m.nsite)]


def tip(side, f):
    n = f"{side}_{f}_fingertip"
    return d.site(n).xpos.copy() if n in sites else d.body(n).xpos.copy()


out = {}
for side, sgn in (("left", -1), ("right", 1)):
    free = m.joint(f"{side}_wrist_joint").qposadr[0]
    js = [i for i in range(m.njnt) if m.joint(i).name.startswith(side + "_") and m.jnt_type[i] == 3]
    qa = m.jnt_qposadr[js]
    lo, hi = m.jnt_range[js].T
    # palm direction: how the tips move when the finger bases flex
    d.qpos[:] = m.qpos0
    mujoco.mj_forward(m, d)
    base = d.body(f"{side}_hand_C_MC").xpos.copy()
    t0 = np.array([tip(side, f) for f in F])
    for f in F[1:]:
        d.qpos[m.joint(f"{side}_{f}_MCP_FE").qposadr[0]] = 0.3
    mujoco.mj_forward(m, d)
    t1 = np.array([tip(side, f) for f in F])
    fwd = t0[2] - base
    fwd /= np.linalg.norm(fwd)
    palm = (t1 - t0)[1:].mean(0)
    palm -= fwd * (palm @ fwd)
    palm /= np.linalg.norm(palm)
    print(side, "fingers point", fwd, "palm faces", palm)
    # fingers toward -x (into the keys), palm toward -z
    A = np.column_stack([fwd, palm, np.cross(fwd, palm)])
    B = np.column_stack([[-1, 0, 0], [0, 0, -1], np.cross([-1, 0, 0], [0, 0, -1])])
    R0 = R.from_matrix(B @ A.T)
    # right thumb is on the low side (-y); left thumb on the high side (+y)
    keys = np.array([[0.012 if i == 0 else 0.0, sgn * (i - 2) * PITCH, 0.0] for i in range(5)])
    curl = {"MCP_FE": 0.45, "PIP": 0.75, "DIP": 0.45}
    q0 = np.array(
        [
            next((v for k, v in curl.items() if m.joint(j).name.endswith(k) and "thumb" not in m.joint(j).name), 0.0)
            for j in js
        ]
    )
    q0 = np.clip(q0, lo + 1e-3, hi - 1e-3)

    def setx(x):
        d.qpos[free : free + 3] = x[:3]
        d.qpos[free + 3 : free + 7] = (R.from_rotvec(x[3:6]) * R0).as_quat(scalar_first=True)
        d.qpos[qa] = x[6:]
        mujoco.mj_kinematics(m, d)

    def res(x):
        setx(x)
        t = np.array([tip(side, f) for f in F])
        return np.r_[(t - keys).ravel() * 300, x[3:6] * 1.0, (x[6:] - q0) * 0.25]

    x0 = np.r_[0.14, 0, 0.09, 0, 0, 0, q0]
    s = least_squares(
        res, x0, bounds=(np.r_[-1, -1, -1, -0.6, -0.6, -0.6, lo], np.r_[1, 1, 1, 0.6, 0.6, 0.6, hi]), max_nfev=200
    )
    setx(s.x)
    t = np.array([tip(side, f) for f in F])
    mujoco.mj_forward(m, d)
    print(side, "tip error mm", 1e3 * np.linalg.norm(t - keys, axis=1), "tilt rad", s.x[3:6], "wrist xyz", s.x[:3])
    print(
        "   self contacts",
        [
            (m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name, round(1e3 * c.dist, 2))
            for c in d.contact
        ],
    )
    out[side] = {
        "wrist_pos": s.x[:3].tolist(),
        "wrist_quat": (R.from_rotvec(s.x[3:6]) * R0).as_quat(scalar_first=True).tolist(),
        "q": dict(zip([m.joint(j).name for j in js], s.x[6:].tolist())),
        "tips": keys.tolist(),
    }
json.dump(out, open(sys.argv[2], "w"), indent=1)
