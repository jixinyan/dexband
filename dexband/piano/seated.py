"""A seated Unitree G1 plays the piano with Sharpa Wave hands: the free wrists are replaced by its two 7-DoF arms."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..keys import FINGERS, F
from ..paths import G1, HANDS_XML, PIANIST_XML, need
from ..robot import ARM, ARMATURE, HAND_OFFSET, KD, KP, LIMIT, mat, mount, quat, text

SEAT = dict(x=0.48, y=-0.04, z=0.70, lean=0.2)
ELBOW_OUT = 0.9  # resting shoulder roll, rad
NULL = 0.15  # pull towards the resting posture in the arm's free direction
POSE = {"waist_pitch": SEAT["lean"], "hip_pitch": -np.pi / 2 - 0.02, "knee": np.pi / 2 + 0.05, "ankle_pitch": -0.03}
TIP = {"thumb": (0.001396165623, 0, 0.000318647069)} | {
    f: (0.003567440755, 0, -0.001245070909) for f in FINGERS[1:]
}  # LEAN's fingertip points


def build(src=HANDS_XML, out=PIANIST_XML):
    """Write one MJCF: the piano scene with free hands + a fixed-pelvis G1, hands bolted to the G1 wrists."""
    src, out = Path(need(src)), Path(out)
    S = ET.parse(src)
    r = S.getroot()
    world = r.find("worldbody")
    G = ET.parse(G1).getroot()
    gm = mujoco.MjModel.from_xml_path(G1)
    gdir = Path(G1).parent / (G.find("compiler").get("meshdir") or "")
    for a in r.find("asset"):
        if a.get("file"):
            a.set("file", str((src.parent / (r.find("compiler").get("meshdir") or "") / a.get("file")).resolve()))
    for d in G.findall("default"):
        for c in d:
            if c.tag == "default":
                r.find("default").append(c)
            else:
                raise SystemExit("G1 has global defaults: " + ET.tostring(c, encoding="unicode"))
    for a in G.find("asset"):
        if a.tag == "mesh" and "rubber" in (a.get("file") or ""):
            continue
        if a.get("file"):
            a.set("file", str((gdir / a.get("file")).resolve()))
        r.find("asset").append(a)
    pelvis = G.find("worldbody/body[@name='pelvis']")
    for par in list(pelvis.iter("body")):
        for el in list(par):
            if (
                el.tag == "freejoint"
                or (el.tag == "joint" and el.get("name") == "floating_base_joint")
                or el.tag in ("site", "camera", "light")
            ):
                par.remove(el)
            elif el.tag == "geom" and (
                "rubber" in (el.get("mesh") or "") or el.get("name") in ("left_hand_collision", "right_hand_collision")
            ):
                par.remove(el)
            elif el.tag == "joint":
                n = el.get("name")
                side = n.split("_")[0]
                key = n.removeprefix(side + "_").removesuffix("_joint")
                if key in ARM:
                    el.set("armature", str(ARMATURE[key]))
                    el.set("damping", "0.05")
                    el.attrib.pop("actuatorfrcrange", None)
                    continue
                th = POSE.get(n.removesuffix("_joint"), POSE.get(key, 0))
                q = np.empty(4)
                mujoco.mju_axisAngle2Quat(q, gm.jnt_axis[gm.joint(n).id], th)
                res = np.empty(4)
                mujoco.mju_mulQuat(res, gm.body(par.get("name")).quat, q)
                par.set("quat", text(res))
                par.remove(el)
    pelvis.set("pos", text([SEAT["x"], SEAT["y"], SEAT["z"]]))
    pelvis.set("quat", "0 0 0 1")
    world.append(pelvis)
    for side in ("left", "right"):
        h = world.find(f"body[@name='{side}_wrist_carriage']")
        world.remove(h)
        for el in list(h):
            if el.tag in ("joint", "freejoint"):
                h.remove(el)
            if el.tag == "inertial":
                el.set("mass", "0.01")
                [el.attrib.pop(k, None) for k in ("diaginertia", "fullinertia")]
                el.set("diaginertia", "1e-5 1e-5 1e-5")
        h.set("pos", f"{HAND_OFFSET} 0 0")
        h.set("quat", text(quat(mount(side, True))))
        h.set("childclass", h.get("childclass") or "h2r_robot")
        pelvis.find(f".//body[@name='{side}_wrist_yaw_link']").append(h)
    for b in pelvis.iter("body"):
        b.attrib.pop("gravcomp", None)
    ex = r.find("contact")
    ex = ex if ex is not None else ET.SubElement(r, "contact")
    for side in ("left", "right"):
        for g in ("wrist_pitch_link", "wrist_yaw_link", "wrist_roll_link"):
            for b in (f"{side}_wrist_carriage", f"{side}_hand_C_MC", f"{side}_thumb_MC"):
                ET.SubElement(ex, "exclude", body1=f"{side}_{g}", body2=b)
        ET.SubElement(
            ex, "exclude", body1=f"{side}_elbow_link", body2=f"{side}_wrist_pitch_link"
        )  # these G1 colliders overlap by design
    for k in r.findall("keyframe"):
        r.remove(k)
    for s in r.findall("sensor"):
        r.remove(s)
    out.parent.mkdir(parents=True, exist_ok=True)
    S.write(out)
    return mujoco.MjModel.from_xml_path(str(out))


class Seated:
    def __init__(self, xml=PIANIST_XML):
        self.m = m = mujoco.MjModel.from_xml_path(str(need(xml)))
        self.d = mujoco.MjData(m)
        self.act = [(m.joint(int(m.actuator_trnid[a, 0])).name, a) for a in range(m.nu)]
        self.kp = {n: m.actuator_gainprm[a, 0] for n, a in self.act}
        J = [(s, a, m.joint(f"{s}_{a}_joint")) for s in ("left", "right") for a in ARM]
        self.aq = np.array([j.qposadr[0] for *_, j in J])
        self.av = np.array([j.dofadr[0] for *_, j in J])
        self.rng = np.array([j.range for *_, j in J])
        self.KP, self.KD, self.LIM = (np.array([D[a] for _, a, _ in J], float) for D in (KP, KD, LIMIT))

    def tip(self, d, side, f):
        b = d.body(f"{side}_{F[f]}_fingertip")
        return b.xpos + b.xmat.reshape(3, 3) @ np.array(TIP[F[f]])

    def arm_path(self, ref):
        """7-DoF arm IK per frame: Levenberg-Marquardt that only accepts improving steps; restarts from other postures when stuck."""
        m, d = self.m, self.d
        T = len(ref["left_wrist_joint"])
        out = np.empty((T, 14))
        worst = 0
        rnd = np.random.default_rng(0)
        for h, side in enumerate(("left", "right")):
            sl = slice(7 * h, 7 * h + 7)
            lo, hi = self.rng[sl].T
            b = m.body(f"{side}_wrist_carriage").id
            y = 1 - 2 * h
            q0 = np.array([0, ELBOW_OUT * y, 0, 0, 0, 0, 0])
            q = q0.copy()
            W = np.array([1, 1, 1, 0.1, 0.1, 0.1, 0.1])

            def err(q, w, Rt):
                d.qpos[self.aq[sl]] = q
                mujoco.mj_kinematics(m, d)
                e = np.empty(6)
                e[:3] = w[:3] - d.xpos[b]
                rv = np.empty(3)
                mujoco.mju_quat2Vel(rv, quat(Rt @ d.xmat[b].reshape(3, 3).T), 1.0)
                e[3:] = 0.15 * rv
                return e

            def solve(q, w, Rt, n):
                lam = 1e-6
                e = err(q, w, Rt)
                for it in range(n):
                    if it > 2 and np.linalg.norm(e[:3]) < 5e-5 and np.linalg.norm(e[3:]) < 7.5e-5:
                        break
                    err(q, w, Rt)
                    mujoco.mj_comPos(m, d)
                    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                    mujoco.mj_jacBody(m, d, jp, jr, b)
                    A = np.r_[jp[:, self.av[sl]], 0.15 * jr[:, self.av[sl]]]
                    for _ in range(8):
                        X = np.linalg.solve(A @ A.T + lam * np.eye(6), np.c_[e, A])
                        s = A.T @ X[:, 0]
                        s *= min(1, 0.3 / max(np.abs(s).max(), 1e-9))
                        z = (np.eye(7) - A.T @ X[:, 1:]) @ (NULL * W * (q0 - q))
                        c = [
                            (np.linalg.norm(err(p, w, Rt)), i, p)
                            for i, p in enumerate((np.clip(q + s + z, lo, hi), np.clip(q + s, lo, hi)))
                        ]
                        n0 = np.linalg.norm(e)
                        best = c[0] if c[0][0] < max(n0, 2e-4) else c[1]
                        if best[0] < max(n0, 2e-4):
                            q = best[2]
                            e = err(q, w, Rt)
                            lam = max(lam / 5, 1e-6)
                            break
                        lam *= 8
                    else:
                        break
                return q, np.linalg.norm(e[:3]) + np.linalg.norm(e[3:])

            for i in range(T):
                w = ref[f"{side}_wrist_joint"][i]
                Rt = mat(w[3:])
                p, r = solve(q, w, Rt, 80 if i == 0 else 15)
                if r > 1e-3:  # stuck: try the rest posture and random ones, keep the nearest good answer
                    C = [(p, r)] + [
                        solve(s, w, Rt, 60)
                        for s in [q0, (q + q0) / 2] + [np.clip(q0 + rnd.normal(0, 0.5, 7), lo, hi) for _ in range(6)]
                    ]
                    good = [c for c in C if c[1] < 1e-3]
                    p, r = (
                        min(good, key=lambda c: np.abs(c[0] - q).max())
                        if good
                        else min(C, key=lambda c: c[1] + 0.02 * np.abs(c[0] - q).max())
                    )
                q = p
                out[i, sl] = q
                worst = max(worst, np.linalg.norm(err(q, w, Rt)[:3]))
        return out, worst
