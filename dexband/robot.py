"""The robot every instrument shares: a Unitree G1 whose rubber hands are replaced by two Sharpa Wave hands."""

import json

import mujoco
import numpy as np

from .paths import DATA

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]

# joint position gains, and the motor limits (Nm) and rotor inertias of the real G1
KP = dict(zip(ARM + LEG, (80, 80, 80, 80, 40, 40, 40, 200, 200, 200, 200, 100, 100)))
KD = dict(zip(ARM + LEG, (3, 3, 3, 3, 1.5, 1.5, 1.5, 8, 8, 8, 8, 3, 3)))
LIMIT = dict(zip(ARM + LEG, (25, 25, 25, 25, 25, 5, 5, 88, 139, 88, 139, 50, 50)))
ARMATURE = dict(zip(ARM + LEG, (0.0036,) * 5 + (0.00425,) * 2 + (0.01018, 0.0251, 0.01018, 0.0251, 0.0072, 0.0072)))
HAND_OFFSET = 0.05  # Sharpa wrist in front of the G1 wrist_yaw axis, m

REST = json.loads((DATA / "rest_pose.json").read_text())  # a relaxed hand over five neighbouring white keys


def text(v):
    """Numbers as an MJCF attribute."""
    return " ".join(f"{x:.9g}" for x in np.ravel(v))


def mat(q):
    r = np.empty(9)
    mujoco.mju_quat2Mat(r, np.array(q, float))
    return r.reshape(3, 3)


def quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ravel(R))
    return q


def mount(side, palm_down=True):
    """Rotation of the Sharpa wrist frame in the G1 wrist_yaw frame: fingers along the forearm."""
    R = mat(REST[side]["wrist_quat"])
    fwd, palm = R.T @ [-1, 0, 0], R.T @ [0, 0, -1]
    y = -1.0 if side == "left" else 1.0
    ex, en = np.array([1.0, 0, 0]), np.array([0, 0, -1.0]) if palm_down else np.array([0, y, 0])
    A = np.c_[fwd, palm, np.cross(fwd, palm)]
    B = np.c_[ex, en, np.cross(ex, en)]
    return B @ A.T
