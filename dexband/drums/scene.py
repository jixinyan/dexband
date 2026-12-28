"""Drum scene: a G1 bolted to its stool (pelvis fixed, waist locked) with closed Sharpa hands, a stick rigidly fixed in each
hand, and a kit with two working pedals. The robot faces +x, the floor is z = 0. The fingers are locked in a fist and the sticks
cannot slip: letting the fingers really hold the sticks works too, but costs accuracy (see the README)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..paths import BASE, G1, HANDS_XML, need
from ..robot import ARM, ARMATURE, HAND_OFFSET, KD, KP, LEG, LIMIT, mount, quat, text

KIT_XML = BASE / "drums/scene.xml"
HZ = 900
SEAT = dict(x=0.0, y=0.0, z=0.6, lean=0.12)
FIST = dict(
    thumb_CMC_FE=0.9,
    thumb_CMC_AA=0.0,
    thumb_MCP_FE=0.7,
    thumb_MCP_AA=0.0,
    thumb_IP=0.6,
    pinky_CMC=0.1,
    **{
        f"{f}_{j}": v
        for f in ("index", "middle", "ring", "pinky")
        for j, v in (("MCP_FE", 1.25), ("MCP_AA", 0.0), ("PIP", 1.5), ("DIP", 0.7))
    },
)
GRIP, ANG = (
    np.array([0.142, 0.0, -0.035]),
    np.radians(55),
)  # stick axis through the fist, angle from the forearm towards the thumb
STICK = dict(butt=0.12, tip=0.275, r=0.007, m=0.055)
# A standard-size kit: 14" snare, 10" and 12" toms, 14" floor tom, 20" x 16" bass drum, 14" hi-hat, 16" crash, 20" ride (metres
# below). c = centre of the playing surface, tilt towards the player (deg), r radius, h depth, hit = target in the pad frame
# (local x points away from the player). The floor tom stands there but is not played.
KIT = {
    "snare": dict(c=(0.45, 0.06, 0.6), tilt=4, r=0.1778, h=0.1397, hit=(-0.03, 0)),
    "tom1": dict(c=(0.71, -0.09, 0.8), tilt=22, r=0.127, h=0.1778, hit=(-0.05, 0)),
    "tom2": dict(c=(0.65, -0.375, 0.8), tilt=22, r=0.1524, h=0.2032, hit=(-0.06, 0)),
    "hat": dict(c=(0.48, 0.37, 0.73), tilt=0, r=0.1778, h=0.004, hit=(-0.12, 0)),
    "crash": dict(c=(0.7, 0.33, 0.98), tilt=20, r=0.2032, h=0.004, hit=(-0.165, 0)),
    "ride": dict(c=(0.44, -0.72, 0.92), tilt=18, r=0.254, h=0.004, hit=(-0.19, 0)),
    "floortom": dict(c=(0.17, -0.59, 0.6), tilt=4, r=0.1778, h=0.3556, hit=(0, 0)),
}
PED = {"kick": dict(side="right", at=(0.22, -0.20), yaw=-0.15), "hat": dict(side="left", at=(0.21, 0.26), yaw=0.28)}
TH_C, TH_R, FOOT_X, FOOT_Z = 0.10, 0.35, 0.075, 0.043  # pressed / rest board angle, ankle place on the board
BK, HC, HEAD_X = 3.2, 0.125, 0.30  # beater and top-hat coupling to the board, kick head distance from the heel hinge
KICK_R, KICK_D = 0.254, 0.2032  # radius and half depth of the bass drum


def Rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def Ry(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1.0, 0], [-np.sin(a), 0, np.cos(a)]])


def axis_frame(z, ref=(0, 0, 1.0)):
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def frame(k):
    """Pad frame: z = surface normal tilted towards the player, x = away from the player."""
    u = np.array([*k["c"][:2], 0.0])
    u /= np.linalg.norm(u)
    a = np.radians(k["tilt"])
    n = -np.sin(a) * u + [0, 0, np.cos(a)]
    x = u - n * (u @ n)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(n, x), n]


def foot_pose(ped, th):
    """World pose of the ankle_roll link when its sole lies on the board at angle th."""
    p = PED[ped]
    R = Rz(p["yaw"]) @ Ry(-th)
    return np.array([*p["at"], 0.02]) + R @ [FOOT_X, 0, FOOT_Z], R


SPREAD = dict(snare=0.042)  # the two hands aim this far left/right of the same target


def target(pad, lift=0.0, side=None):
    """World point of the stick-tip centre at contact, and the pad normal.  hho = the open (raised) top hat."""
    k = KIT["hat" if pad.startswith("hh") else pad]
    R = frame(k)
    drum = k["h"] > 0.01
    top = 0 if drum else k["h"] / 2 + (HC * (TH_R - TH_C) if pad == "hho" else 0)
    hx, hy = k["hit"]
    hy += dict(left=1, right=-1).get(side, 0) * SPREAD.get(pad, 0.03) * (1 if R[1, 1] > 0 else -1)
    return np.array(k["c"]) + R @ [hx, hy, top + STICK["r"] + 0.001 + lift], R[:, 2]


def furniture(world, m):
    """Stool and stands, display only: nothing here collides or weighs anything."""

    def g(kind, **k):
        k = dict(type=kind, contype="0", conaffinity="0", mass="0", group="1", **k)
        ET.SubElement(world, "geom", {a: (v if isinstance(v, str) else text(v)) for a, v in k.items()})

    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    low = 9.0  # lowest point of the seat
    for i in range(m.ngeom):
        if (
            m.body(m.geom_bodyid[i]).name in ("pelvis", "left_hip_roll_link", "right_hip_roll_link")
            and m.geom_dataid[i] >= 0
        ):
            a, n = m.mesh_vertadr[m.geom_dataid[i]], m.mesh_vertnum[m.geom_dataid[i]]
            low = min(
                low, float((m.mesh_vert[a : a + n] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])[:, 2].min())
            )
    steel, dark = dict(rgba=".72 .73 .76 1"), dict(rgba=".12 .12 .14 1")
    g("cylinder", size=[0.15, 0.022], pos=[-0.03, 0, low - 0.02], **dark)
    g("cylinder", size=[0.018, (low - 0.04) / 2], pos=[-0.03, 0, (low - 0.04) / 2], **steel)

    def tripod(x, y, z, R=0.16, a0=0.3, h=0.16):
        g("capsule", fromto=[x, y, 0.05, x, y, z], size=[0.007], **steel)
        for k in range(3):
            a = a0 + k * 2 * np.pi / 3
            g("capsule", fromto=[x, y, h, x + R * np.cos(a), y + R * np.sin(a), 0.008], size=[0.006], **steel)

    tripod(-0.03, 0, 0.12, 0.15, 0.6, 0.12)
    for n, above, R, a0 in (
        ("hat", 0.07, 0.15, 1.3),
        ("crash", 0.015, 0.18, 0.6),
        ("ride", 0.015, 0.18, 0.2),
        ("snare", -0.09, 0.13, 0.0),
        ("tom1", -0.13, 0.13, 1.0),
        ("tom2", -0.14, 0.13, 0.4),
    ):
        x, y, z = KIT[n]["c"]
        tripod(x, y, z + above, R, a0)


def build(path=KIT_XML):
    """Write the drum scene: the seated robot of the piano scene with closed hands, two sticks, the kit and its pedals."""
    hand = need(HANDS_XML)
    H = ET.parse(hand).getroot()
    G = ET.parse(G1).getroot()
    gm = mujoco.MjModel.from_xml_path(G1)
    hm = mujoco.MjModel.from_xml_path(str(hand))
    gdir = Path(G1).parent / (G.find("compiler").get("meshdir") or "")
    add = lambda p, t, **k: ET.SubElement(p, t, {a: (v if isinstance(v, str) else text(v)) for a, v in k.items()})
    r = ET.Element("mujoco", model="dr_kit")
    add(r, "compiler", angle="radian", inertiafromgeom="false")
    add(
        add(
            r,
            "option",
            timestep=1 / HZ,
            integrator="implicitfast",
            solver="Newton",
            iterations="30",
            cone="elliptic",
            impratio="5",
        ),
        "flag",
        nativeccd="enable",
    )
    D = H.find("default")
    r.append(D)
    A, W, C, E, U = (add(r, t) for t in ("asset", "worldbody", "contact", "equality", "actuator"))
    for d in G.findall("default"):
        [D.append(c) for c in list(d)]
    for a in H.find("asset"):
        if a.get("name", "").split("_")[0] in ("piano", "key"):
            continue
        if a.get("file"):
            a.set("file", str((hand.parent / (H.find("compiler").get("meshdir") or "") / a.get("file")).resolve()))
        A.append(a)
    for a in G.find("asset"):
        if a.tag == "mesh" and "rubber" in (a.get("file") or ""):
            continue
        if a.get("file"):
            a.set("file", str((gdir / a.get("file")).resolve()))
        A.append(a)
    for e in H.find("contact"):
        if not e.get("body1").startswith("object"):
            C.append(e)
    now = {}

    def bake(model, par, el, th):
        """Remove a joint and keep its angle th in the body orientation."""
        n = par.get("name")
        q, res = np.empty(4), np.empty(4)
        mujoco.mju_axisAngle2Quat(q, model.jnt_axis[model.joint(el.get("name")).id], th)
        mujoco.mju_mulQuat(res, now.get(n, model.body(n).quat.copy()), q)
        now[n] = res
        par.set("quat", text(res))
        [par.attrib.pop(k, None) for k in ("euler", "axisangle", "xyaxes", "zaxis")]
        par.remove(el)

    pelvis = G.find("worldbody/body[@name='pelvis']")
    for par in list(pelvis.iter("body")):
        for el in list(par):
            if (
                el.tag == "freejoint"
                or el.get("name") == "floating_base_joint"
                or el.tag in ("site", "camera", "light")
            ):
                par.remove(el)
            elif el.tag == "geom" and (
                "rubber" in (el.get("mesh") or "") or el.get("name") in ("left_hand_collision", "right_hand_collision")
            ):
                par.remove(el)
            elif el.tag == "joint":
                n = el.get("name")
                key = n.removeprefix(n.split("_")[0] + "_").removesuffix("_joint")
                if key in LIMIT:
                    el.set("armature", str(ARMATURE[key]))
                    el.set("damping", "0.05")
                    el.attrib.pop("actuatorfrcrange", None)
                else:
                    bake(gm, par, el, SEAT["lean"] if n == "waist_pitch_joint" else 0.0)
        par.attrib.pop("gravcomp", None)
    pelvis.set("pos", text([SEAT["x"], SEAT["y"], SEAT["z"]]))
    W.append(pelvis)
    for side in ("left", "right"):
        y = 1.0 if side == "left" else -1.0
        h = H.find(f"worldbody/body[@name='{side}_wrist_carriage']")
        for el in list(h):
            if el.tag in ("joint", "freejoint"):
                h.remove(el)
            if el.tag == "inertial":
                el.attrib.pop("fullinertia", None)
                el.set("mass", "0.01")
                el.set("diaginertia", "1e-5 1e-5 1e-5")
        for par in list(h.iter("body")):
            for el in [e for e in par if e.tag == "joint"]:
                bake(hm, par, el, FIST[el.get("name").removeprefix(side + "_")])
        h.set("pos", f"{HAND_OFFSET} 0 0")
        h.set("quat", text(quat(mount(side, True))))
        h.set("childclass", h.get("childclass") or "h2r_robot")
        wy = pelvis.find(f".//body[@name='{side}_wrist_yaw_link']")
        wy.append(h)
        stick = axis_frame(np.array([np.cos(ANG), -y * np.sin(ANG), 0.0]))
        s = add(wy, "body", name=f"{side}_stick", pos=GRIP, quat=quat(stick))
        L = STICK["butt"] + STICK["tip"]
        I = STICK["m"] * L**2 / 12
        add(s, "inertial", pos=[0, 0, 0.06], mass=[STICK["m"]], diaginertia=[I, I, 2e-6])
        wood = dict(group="1", condim="3", friction=".4 .005 .0001")
        add(
            s,
            "geom",
            name=f"{side}_shaft",
            type="capsule",
            fromto=[0, 0, -STICK["butt"], 0, 0, STICK["tip"] - 0.012],
            size=[STICK["r"] - 0.001],
            rgba=".87 .68 .42 1",
            **wood,
        )
        add(
            s,
            "geom",
            name=f"{side}_tip",
            type="sphere",
            pos=[0, 0, STICK["tip"]],
            size=[STICK["r"] + 0.001],
            rgba=".93 .78 .55 1",
            **wood,
        )
        add(s, "site", name=f"{side}_tip", pos=[0, 0, STICK["tip"]], size=[0.002], group="5")
        for g in ("wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link"):
            for b in [b.get("name") for b in h.iter("body")] + [f"{side}_stick"]:
                add(C, "exclude", body1=f"{side}_{g}", body2=b)
        add(C, "exclude", body1="pelvis", body2=f"{side}_hip_roll_link")
        add(
            C, "exclude", body1=f"{side}_elbow_link", body2=f"{side}_wrist_pitch_link"
        )  # these G1 colliders overlap by design
    add(W, "geom", name="floor", type="plane", size="0 0 1", rgba=".7 .7 .72 1", group="1")
    red = dict(rgba=".55 .10 .12 1", group="1", contype="0", conaffinity="0")
    steel = dict(rgba=".6 .6 .62 1", group="1")
    skin = dict(
        solref="-270000 -117",
        solimp=".95 .99 .001",
        priority="1",
        friction=".4 .005 .0001",
        condim="3",
        group="1",
        rgba=".93 .93 .90 1",
    )
    brass = dict(skin, solref="-400000 -250", rgba=".83 .66 .25 1")
    disc = lambda m, R: [m * R * R / 4, m * R * R / 4, m * R * R / 2]
    for n, k in KIT.items():
        kw = dict(name=n, pos=k["c"], quat=quat(frame(k)))
        top = dict(name=f"pad_{n}", type="cylinder", size=[k["r"], k["h"] / 2])
        if k["h"] > 0.01:
            b = add(W, "body", **kw)
            add(b, "geom", pos=[0, 0, -k["h"] / 2], **top, **skin)
            add(
                b,
                "geom",
                name=f"shell_{n}",
                type="cylinder",
                size=[k["r"] + 0.004, k["h"] / 2 - 0.006],
                pos=[0, 0, -k["h"] / 2 - 0.003],
                **red,
            )
        elif n == "hat":
            b = add(W, "body", name="hat_bottom", pos=np.array(k["c"]) - [0, 0, 0.006])
            add(
                b,
                "geom",
                name="hat_bottom",
                type="cylinder",
                size=[k["r"], 0.002],
                **dict(brass, solref=".004 1", rgba=".72 .56 .2 1"),
            )
            b = add(W, "body", **kw)
            add(b, "joint", name="hat_slide", type="slide", axis="0 0 1", range="-.002 .045", damping="2")
            add(b, "inertial", pos="0 0 0", mass=".45", diaginertia=disc(0.45, k["r"]))
            add(b, "geom", **top, **brass)
        else:
            b = add(W, "body", **kw)
            I = disc(0.8, k["r"])
            w = 2 * np.pi * (2.0 if n == "crash" else 3.0)
            for a, ax in (("x", "1 0 0"), ("y", "0 1 0")):
                add(
                    b,
                    "joint",
                    name=f"{n}_{a}",
                    type="hinge",
                    axis=ax,
                    stiffness=[I[0] * w * w],
                    damping=[2 * 0.3 * I[0] * w],
                    range="-.5 .5",
                )
            add(b, "inertial", pos="0 0 0", mass=".8", diaginertia=I)
            add(b, "geom", **top, **brass)
    for n, p in PED.items():
        b0 = add(W, "body", name=f"base_{n}", pos=[*p["at"], 0.02], quat=quat(Rz(p["yaw"])))
        b = add(b0, "body", name=f"pedal_{n}")
        add(
            b,
            "joint",
            name=f"pedal_{n}",
            type="hinge",
            axis="0 -1 0",
            range=[0.03, TH_R],
            stiffness="5",
            springref=[TH_R + 0.3],
            damping=".03",
            armature=".001",
        )
        add(b, "inertial", pos=".12 0 0", mass=".35", diaginertia=".0004 .0017 .002")
        add(
            b,
            "geom",
            name=f"board_{n}",
            type="box",
            size=".12 .045 .004",
            pos=".12 0 .004",
            friction="1 .005 .0001",
            solref=".005 1",
            rgba=".35 .36 .38 1",
            group="1",
        )
        add(C, "exclude", body1="world", body2=f"pedal_{n}")
        if n == "kick":
            b = add(b0, "body", name="beater", pos=[HEAD_X - 0.024, 0, 0.10])
            add(b, "joint", name="beater", type="hinge", axis="0 1 0", damping=".001", armature=".0001")
            add(b, "inertial", pos="0 0 .105", mass=".09", diaginertia="6e-5 6e-5 2e-5")
            add(C, "exclude", body1="world", body2="beater")
            add(
                b,
                "geom",
                name="beater_rod",
                type="capsule",
                fromto="0 0 0 0 0 .1",
                size=".004",
                contype="0",
                conaffinity="0",
                **steel,
            )
            add(b, "geom", name="beater", type="sphere", pos="0 0 .12", size=".022", rgba=".95 .95 .92 1", group="1")
            d = Rz(p["yaw"])[:, 0]
            b = add(
                W, "body", name="kick", pos=np.array([*p["at"], KICK_R + 0.01]) + HEAD_X * d, quat=quat(axis_frame(-d))
            )
            add(
                b,
                "geom",
                name="pad_kick",
                type="cylinder",
                size=[KICK_R, KICK_D],
                pos=[0, 0, -KICK_D],
                **dict(skin, solref="-120000 -200"),
            )
            add(
                b,
                "geom",
                name="shell_kick",
                type="cylinder",
                size=[KICK_R + 0.005, KICK_D - 0.008],
                pos=[0, 0, -KICK_D],
                **red,
            )
    eq = dict(solref=".0035 1", solimp=".97 .995 .001")
    add(E, "joint", joint1="beater", joint2="pedal_kick", polycoef=[BK * TH_C, -BK, 0, 0, 0], **eq)
    add(E, "joint", joint1="hat_slide", joint2="pedal_hat", polycoef=[-HC * TH_C, HC, 0, 0, 0], **eq)
    for side in ("left", "right"):
        for a in ARM + LEG:
            add(
                U,
                "general",
                name=f"{side}_{a}",
                joint=f"{side}_{a}_joint",
                biastype="affine",
                gainprm=[KP[a]],
                biasprm=[0, -KP[a], -KD[a]],
                forcerange=[-LIMIT[a], LIMIT[a]],
            )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(r).write(path)
    furniture(W, mujoco.MjModel.from_xml_path(str(path)))
    ET.ElementTree(r).write(path)
    return mujoco.MjModel.from_xml_path(str(path))
