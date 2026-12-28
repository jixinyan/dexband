"""Guitar geometry and scene. Guitar frame: origin at the nut on the fret plane, u = nut -> bridge, v = low E -> high e,
n = out of the fretboard. Real size: 648 mm scale. Every string has one sprung key per fret for the left hand and one for the pick."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator

from ..paths import BASE, PIANIST_XML, need
from ..robot import quat, text

GUITAR_XML = BASE / "guitar/scene.xml"
PTIP = np.array([0.0276 + 0.016, 0.002, 0.0])  # pick tip in the right index distal frame
SCALE, NF, OPEN = 0.648, 15, (40, 45, 50, 55, 59, 64)
WIDEN = 1.0  # string index 0 = low E ... 5 = high e
ACTION, RS, RP = 0.0015, 0.0006, 0.0015
PICK_U = 0.648 - 0.115  # string travel to the fret, string radius, pick tip radius, picking place
fret_u = lambda f: SCALE * (1 - 2 ** (-np.asarray(f, float) / 12))
gap = lambda u: WIDEN * (0.007 + 0.0035 * np.asarray(u) / SCALE)
sv = lambda s, u: (np.asarray(s) - 2.5) * gap(u)


def press_u(f):
    return 0.42 * fret_u(f - 1) + 0.58 * fret_u(f)  # press a little behind the fret wire


# guitar pose in the torso frame: centre of the strings at the picking place, neck elevation, neck forward yaw, face tilt
POSE = dict(
    x=0.1865, y=0.12, z=0.1746, el=0.431, yaw=0.1814, tilt=0.0265, lean=0.05
)  # found by a search over guitar poses for reach and joint margin


def frame(P):
    ce, se, cy, sy = np.cos(P["el"]), np.sin(P["el"]), np.cos(P["yaw"]), np.sin(P["yaw"])
    u = np.array([-ce * sy, -ce * cy, -se])  # nut is left, up and forward
    n0 = np.array([np.cos(P["tilt"]), 0, np.sin(P["tilt"])])
    n = n0 - u * (n0 @ u)
    n /= np.linalg.norm(n)
    v = np.cross(n, u)
    R = np.c_[u, v, n]
    return R, np.array([P["x"], P["y"], P["z"]]) - R @ [PICK_U, 0, 0]


def base(P, pos=(0, 0, 0.70)):
    """The seated robot of the piano scene without the piano, facing +x."""
    src = need(PIANIST_XML)
    S = ET.parse(src)
    r = S.getroot()
    w = r.find("worldbody")
    md = src.parent / (r.find("compiler").get("meshdir") or "")
    for e in list(w):
        if e.get("name") in ("table", "object_piano_base"):
            w.remove(e)
    for e in list(r.find("contact")):
        if any("object" in (v or "") or "table" in (v or "") for v in e.attrib.values()):
            r.find("contact").remove(e)
    for a in list(r.find("asset")):
        if a.get("file"):
            a.set("file", str((md / a.get("file")).resolve()))
        if a.tag == "mesh" and "object" in (a.get("name") or ""):
            r.find("asset").remove(a)
    p = w.find("body[@name='pelvis']")
    p.set("pos", text(pos))
    p.set("quat", "1 0 0 0")
    p.find(".//body[@name='torso_link']").set("quat", text([np.cos(P["lean"] / 2), 0, np.sin(P["lean"] / 2), 0]))
    return S


BODY_TOP, THICK = -0.012, 0.042  # guitar top lies 12 mm below the fret plane
_W = np.array(
    [
        (0.42, 0.100),
        (0.44, 0.118),
        (0.47, 0.124),
        (0.53, 0.106),
        (0.56, 0.104),
        (0.62, 0.128),
        (0.67, 0.142),
        (0.71, 0.135),
        (0.74, 0.105),
        (0.757, 0.055),
        (0.762, 0.0),
    ]
)

halfw = PchipInterpolator(*_W.T)


def slab(us, lo, hi, z0, z1):
    """Closed mesh of a plate whose edge is v = lo(u) .. hi(u)."""
    n = len(us)
    V = np.r_[
        np.c_[us, lo, np.full(n, z0)],
        np.c_[us, hi, np.full(n, z0)],
        np.c_[us, lo, np.full(n, z1)],
        np.c_[us, hi, np.full(n, z1)],
    ]
    Fc = []
    for i in range(n - 1):
        a, b, c, d = i, i + 1, n + i, n + i + 1
        Fc += [(a, c, b), (b, c, d)]
        e = 2 * n
        Fc += [
            (a + e, b + e, c + e),
            (b + e, d + e, c + e),
            (a, b, a + e),
            (b, b + e, a + e),
            (c, c + e, d),
            (d, c + e, d + e),
        ]
    Fc += [(0, 2 * n, n), (n, 2 * n, 3 * n), (n - 1, 2 * n - 1, 3 * n - 1), (2 * n - 1, 4 * n - 1, 3 * n - 1)]
    return V, np.array(Fc)


STR_N = 0.0021  # height of the string axis at the picking place (rest)


def add_guitar(S, P):
    r = S.getroot()
    torso = r.find(".//body[@name='torso_link']")
    As = r.find("asset")
    R, o = frame(P)
    g = ET.SubElement(torso, "body", name="gt_guitar", pos=text(o), quat=text(quat(R)), childclass="gt")
    D = ET.SubElement(r.find("default"), "default", {"class": "gt"})
    ET.SubElement(D, "geom", contype="0", conaffinity="0", density="0", group="2", condim="3")
    ET.SubElement(g, "inertial", pos=".5 0 -.03", mass="2.5", diaginertia=".02 .08 .09")
    for n, c, sp in (
        ("gt_wood", ".72 .16 .08 1", 0.6),
        ("gt_maple", ".80 .62 .38 1", 0.3),
        ("gt_rose", ".20 .11 .07 1", 0.2),
        ("gt_steel", ".80 .81 .84 1", 0.8),
        ("gt_white", ".93 .92 .88 1", 0.4),
        ("gt_black", ".06 .06 .07 1", 0.4),
        ("gt_brass", ".83 .66 .30 1", 0.7),
    ):
        ET.SubElement(As, "material", name=n, rgba=c, specular=str(sp), shininess=".6")

    def mesh(name, us, lo, hi, z0, z1, mat):
        V, Fc = slab(np.asarray(us), np.asarray(lo), np.asarray(hi), z0, z1)
        ET.SubElement(As, "mesh", name=name, vertex=text(V), face=" ".join(map(str, Fc.ravel())), inertia="shell")
        ET.SubElement(g, "geom", name=name, type="mesh", mesh=name, material=mat)

    u = np.linspace(0.42, 0.762, 60)
    mesh("gt_body", u, -halfw(u), halfw(u), BODY_TOP - THICK, BODY_TOP, "gt_wood")
    t = np.linspace(0, 1, 14)
    h = 0.335 + 0.085 * t
    mesh(
        "gt_horn1",
        h,
        -(0.066 + 0.036 * t**0.5 + 0.002),
        -(0.052 - 0.02 * t**2) - 0.02 * (1 - t) ** 0.5 * 0 - 0.004,
        BODY_TOP - THICK,
        BODY_TOP,
        "gt_wood",
    )
    h = 0.365 + 0.055 * t
    mesh("gt_horn2", h, 0.060 - 0.025 * t**2, 0.072 + 0.030 * t**0.5, BODY_TOP - THICK, BODY_TOP, "gt_wood")
    u = np.linspace(0.44, 0.64, 30)
    mesh(
        "gt_guard", u, np.full(30, -0.045), np.minimum(halfw(u) - 0.012, 0.095), BODY_TOP, BODY_TOP + 0.002, "gt_white"
    )
    G = lambda **k: ET.SubElement(g, "geom", **{a: (v if isinstance(v, str) else text(v)) for a, v in k.items()})
    hw = lambda x: 2.5 * gap(x) + 0.004
    e = np.linspace(0, 0.47, 5)
    for i in range(4):  # neck: collides with the left hand
        a, b = e[i], e[i + 1]
        w = hw((a + b) / 2)
        G(
            name=f"gt_board{i}",
            type="box",
            pos=[(a + b) / 2, 0, -0.004],
            size=[(b - a) / 2, w, 0.003],
            material="gt_rose",
            contype="2",
            priority="1",
            solref=".006 1",
        )
        G(
            name=f"gt_neck{i}",
            type="box",
            pos=[(a + b) / 2, 0, -0.0145],
            size=[(b - a) / 2, w - 0.004, 0.0075],
            material="gt_maple",
            contype="2",
            priority="1",
            solref=".006 1",
        )
    G(
        name="gt_neckall", type="box", pos=[0.15, 0, -0.0115], size=[0.32, 0.0265, 0.0105], rgba="0 1 0 0", group="4"
    )  # proxy for the IK only, collides with nothing
    G(name="gt_heel", type="box", pos=[0.45, 0, -0.03], size=[0.05, 0.026, 0.02], material="gt_maple")
    G(
        name="gt_col_body",
        type="box",
        pos=[0.6, 0, BODY_TOP - THICK / 2],
        size=[0.155, 0.125, THICK / 2],
        rgba="1 0 0 0",
        contype="8",
        group="4",
    )
    G(
        name="gt_head",
        type="box",
        pos=[-0.085, 0.004, -0.014],
        size=[0.085, 0.036, 0.007],
        material="gt_maple",
        contype="2",
    )
    G(name="gt_nut", type="box", pos=[-0.0015, 0, 0.0005], size=[0.002, hw(0), 0.002], material="gt_white")
    for i in range(6):
        G(
            name=f"gt_peg{i}",
            type="cylinder",
            pos=[-0.03 - 0.023 * i, -0.022 + 0.006 * i * 0.6, -0.004],
            size=[0.004, 0.006],
            material="gt_steel",
        )
        G(
            name=f"gt_tuner{i}",
            type="ellipsoid",
            pos=[-0.03 - 0.023 * i, -0.045, -0.014],
            size=[0.007, 0.010, 0.004],
            material="gt_steel",
        )
    for f in range(1, NF + 5):
        x = float(fret_u(f))
        G(
            name=f"gt_fret{f}",
            type="capsule",
            fromto=[x, -hw(x), -0.0009, x, hw(x), -0.0009],
            size=[0.0009],
            material="gt_steel",
        )
    for f in (3, 5, 7, 9, 12, 15):
        for k in (-1, 1) if f == 12 else (0,):
            G(
                name=f"gt_dot{f}_{k}",
                type="cylinder",
                pos=[float(fret_u(f - 0.5)), 0.013 * k, -0.0012],
                size=[0.003, 0.0004],
                material="gt_white",
            )
    G(name="gt_bridge", type="box", pos=[SCALE + 0.004, 0, -0.005], size=[0.012, 0.036, 0.006], material="gt_steel")
    for i, x in enumerate((0.475, 0.61)):
        G(name=f"gt_pickup{i}", type="box", pos=[x, 0, -0.009], size=[0.009, 0.036, 0.004], material="gt_black")
    for i in range(3):
        G(
            name=f"gt_knob{i}",
            type="cylinder",
            pos=[0.665 + 0.022 * i, 0.072 + 0.004 * i - 0.010 * i * i, -0.007],
            size=[0.008, 0.006],
            material="gt_brass",
        )
    for s in range(6):
        w = 0.0008 - 0.00008 * s
        G(
            name=f"gt_wire{s}",
            type="capsule",
            fromto=[0, sv(s, 0), STR_N, SCALE, sv(s, SCALE), STR_N],
            size=[w],
            material="gt_brass" if s < 3 else "gt_steel",
        )
        for f in range(1, NF + 1):
            a, b = float(fret_u(f - 1)) + 0.0012, float(fret_u(f)) - 0.0012
            key(g, f"gt_s{s}f{f:02d}", [a, sv(s, a), STR_N, b, sv(s, b), STR_N], ACTION, 1.0 / ACTION, "2")
        a, b = PICK_U - 0.03, PICK_U + 0.03
        key(g, f"gt_p{s}", [a, sv(s, a), STR_N, b, sv(s, b), STR_N], 0.004, 400.0, "4")
    R_ = r.find(".//body[@name='right_index_DP']")
    p0 = np.array([0.020, 0.006, 0])
    d = (PTIP - p0) / np.linalg.norm(PTIP - p0)
    tip = PTIP - RP * d  # PTIP is the lowest point of the pick
    ET.SubElement(
        R_,
        "geom",
        name="gt_pick",
        type="sphere",
        pos=text(tip),
        size=str(RP),
        contype="0",
        conaffinity="4",
        density="0",
        condim="3",
        friction=".15 .005 .0001",
        material="gt_black",
        solref=".004 1",
        group="2",
    )
    ET.SubElement(
        R_,
        "geom",
        name="gt_pickblade",
        type="box",
        pos=text((p0 + tip) / 2),
        quat=text(quat(np.c_[d, np.cross([0, 0, 1.0], d), [0, 0, 1.0]])),
        size=text([np.linalg.norm(tip - p0) / 2, 0.0008, 0.006]),
        contype="0",
        conaffinity="0",
        density="0",
        material="gt_black",
        group="2",
    )
    for b in r.iter("body"):
        n = b.get("name") or ""
        for x in b.findall("geom"):
            if x.get("contype") == "0" or x.get("class") == "visual":
                continue
            if n.startswith("left_") and "_link" not in n:
                x.set("conaffinity", "3")
            elif n.startswith("right_") and not any(k in n for k in ("hip", "knee", "ankle", "shoulder")):
                x.set("conaffinity", "9")
    return S


def key(g, name, ft, travel, k, con):
    m = 0.01
    b = ET.SubElement(g, "body", name=name)
    ET.SubElement(b, "inertial", pos=text((np.array(ft[:3]) + ft[3:]) / 2), mass=str(m), diaginertia="1e-6 1e-6 1e-6")
    ET.SubElement(
        b,
        "joint",
        name=name,
        type="slide",
        axis="0 0 -1",
        range=f"0 {travel}",
        limited="true",
        stiffness=text([k]),
        damping=text([1.4 * np.sqrt(k * m)]),
        solreflimit=".004 1",
        solimplimit=".99 .999 .0001",
    )
    ET.SubElement(
        b,
        "geom",
        name=name,
        type="capsule",
        fromto=text(ft),
        size=str(RS),
        contype=con,
        condim="3",
        friction=".15 .005 .0001" if con == "4" else ".9 .005 .0001",
        rgba=".9 .9 .9 0",
        group="4",
        priority="1",
        solref=".012 1",
        solimp=".95 .99 .0005",
    )


def build(P=POSE, out=GUITAR_XML, pos=(0, 0, 0.70)):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    S = add_guitar(base(P, pos), P)
    S.write(out)
    return mujoco.MjModel.from_xml_path(str(out))
