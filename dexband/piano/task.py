"""Package one plan as an h2r demo (piano = fixed base + 88 sprung hinges) and join it with the Sharpa robot, which gives the
task folder LeanRetarget imports. Runs in the environment of h2r-bench: python -m dexband.piano.task SONG, see lean.py."""

import json
import pickle
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from h2r_bench.evaluation.task import prepare_task
from h2r_bench.preprocess.scene import compiled_parameters, numbers, scene_xml
from h2r_io.demo import seal_demo
from h2r_io.files import content_hash, write_json
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as R

from ..keys import (
    ARM,
    BL,
    BTOP,
    BW,
    CLEAR,
    DAMP,
    HINGE_X,
    KEY_BOTTOM,
    SPRINGREF,
    STIFF,
    TABLE,
    WH,
    WL,
    WW,
    F,
    is_black,
    key_max,
    key_y,
    width,
)
from ..paths import EXAMPLE as EX
from ..paths import LEAN
from ..robot import REST as rest


def package(out):
    midi = out / "score.mid"
    plan = pickle.load(open(out / "plan.pkl", "rb"))
    T = len(plan["t"])
    demo = out / "demo_src"
    for old in (demo, out / "task"):  # both are only ever written here
        if old.exists():
            shutil.rmtree(old)
    (demo / "meshes").mkdir(parents=True)

    # ---------- piano geometry, each key in a frame at its hinge ----------
    def box(lo, hi):
        v = np.array([[(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        f = np.array(
            [
                [0, 1, 3],
                [0, 3, 2],
                [4, 6, 7],
                [4, 7, 5],
                [0, 4, 5],
                [0, 5, 1],
                [2, 3, 7],
                [2, 7, 6],
                [0, 2, 6],
                [0, 6, 4],
                [1, 5, 7],
                [1, 7, 3],
            ]
        )
        return v, f

    def obj(name, boxes):
        lines, n = [], 0
        F_ = []
        for v, f in boxes:
            lines += ["v %.9f %.9f %.9f" % tuple(p) for p in v]
            F_ += ["f %d %d %d" % tuple(t + n + 1) for t in f]
            n += len(v)
        (demo / "meshes" / name).write_text("\n".join(lines + F_) + "\n")
        return f"meshes/{name}"

    def inertia(boxes, mass):
        vol = np.array([np.prod(np.ptp(v, 0)) for v, _ in boxes])
        ms = mass * vol / vol.sum()
        cs = np.array([v.mean(0) for v, _ in boxes])
        com = ms @ cs / mass
        I = np.zeros((3, 3))
        for m, c, (v, _) in zip(ms, cs, boxes):
            s = np.ptp(v, 0)
            d = c - com
            I += np.diag(
                [m * (s[1] ** 2 + s[2] ** 2), m * (s[0] ** 2 + s[2] ** 2), m * (s[0] ** 2 + s[1] ** 2)]
            ) / 12 + m * (d @ d * np.eye(3) - np.outer(d, d))
        return com, I

    zmid = KEY_BOTTOM + WH / 2
    parts, resources, pos, colour = {}, {}, {}, {}
    base_boxes = [box([-0.05, -width / 2, TABLE - zmid], [-0.002, width / 2, 0.035])]
    resources["piano_base"] = {"visual": obj("base.obj", base_boxes), "collision": [obj("base_c0.obj", base_boxes)]}
    com, I = inertia(base_boxes, 5.0)
    parts["piano_base"] = dict(mass_kg=5.0, com_m=com.tolist(), inertia_kg_m2=I.tolist())
    pos["piano_base"] = np.array([HINGE_X, 0, zmid])
    colour["piano_base"] = "0.08 0.08 0.09 1"
    names = [f"key_{k:02d}" for k in range(88)]
    joints = {}
    for k, n in enumerate(names):
        if is_black[k]:
            boxes = [box([0, -BW / 2, -WH / 2 + 0.002], [BL, BW / 2, WH / 2 + BTOP])]
        else:
            lo = -WW / 2 if k == 0 or not is_black[k - 1] else key_y[k - 1] + BW / 2 + CLEAR - key_y[k]
            hi = WW / 2 if k == 87 or not is_black[k + 1] else key_y[k + 1] - BW / 2 - CLEAR - key_y[k]
            boxes = [
                box([BL + 0.0015, -WW / 2, -WH / 2], [WL, WW / 2, WH / 2]),
                box([0, lo, -WH / 2], [BL + 0.0015, hi, WH / 2]),
            ]
        resources[n] = {
            "visual": obj(f"{n}.obj", boxes),
            "collision": [obj(f"{n}_c{i}.obj", [b]) for i, b in enumerate(boxes)],
        }
        mass = 0.02 if is_black[k] else 0.04
        com, I = inertia(boxes, mass)
        parts[n] = dict(mass_kg=mass, com_m=com.tolist(), inertia_kg_m2=I.tolist())
        pos[n] = np.array([HINGE_X, key_y[k], zmid])
        colour[n] = "0.06 0.06 0.07 1" if is_black[k] else "0.96 0.95 0.92 1"
        joints[f"{n}_hinge"] = dict(
            type="hinge",
            parent="piano_base",
            child=n,
            axis=[0.0, 1.0, 0.0],
            origin_m=[0.0, 0.0, 0.0],
            rest_pos_m=(pos[n] - pos["piano_base"]).tolist(),
            rest_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
            limits_rad=[0.0, key_max(k)],
            damping=DAMP,
            friction=0.0,
            armature=ARM,
            stiffness=STIFF,
            springref_rad=SPRINGREF,
            actuated=False,
        )
    for n in parts:
        parts[n].update(
            source_id=n, provenance="benchmark_nominal", basis="RoboPianist key constants", source_mesh_sha256=None
        )

    # ---------- scene ----------
    ex = json.load(open(EX / "demo/scene.json"))
    settings = ex["settings"]
    table = dict(center_xy_m=[-0.05, 0.0], size_xy_m=[0.25, width + 0.1], height_m=TABLE, thickness_m=0.02)
    root, assets, world = scene_xml({**settings, "table": table, "floor": True})
    bodies = {}
    for n in parts:
        par = world if n == "piano_base" else bodies["piano_base"]
        p = pos[n] if n == "piano_base" else pos[n] - pos["piano_base"]
        b = bodies[n] = ET.SubElement(par, "body", name=f"object_{n}", pos=numbers(p), quat="1 0 0 0")
        if n != "piano_base":
            j = joints[f"{n}_hinge"]
            ET.SubElement(
                b,
                "joint",
                name=f"object_{n}_hinge",
                type="hinge",
                axis="0 1 0",
                pos="0 0 0",
                range=numbers(j["limits_rad"]),
                limited="true",
                damping=str(DAMP),
                frictionloss="0.0",
                armature=str(ARM),
                stiffness=str(STIFF),
                springref=str(SPRINGREF),
            )
        val, axes = np.linalg.eigh(np.array(parts[n]["inertia_kg_m2"]))
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        ET.SubElement(
            b,
            "inertial",
            pos=numbers(parts[n]["com_m"]),
            mass=str(parts[n]["mass_kg"]),
            quat=numbers(R.from_matrix(axes).as_quat(scalar_first=True)),
            diaginertia=numbers(val),
        )
        for kind, files in (("visual", [resources[n]["visual"]]), ("collision", resources[n]["collision"])):
            for i, f in enumerate(files):
                key = f"{n}_visual" if kind == "visual" else f"{n}_collision_{i}"
                c = "0" if kind == "visual" else "1"
                ET.SubElement(assets, "mesh", name=key, file=f)
                ET.SubElement(
                    b,
                    "geom",
                    name=key,
                    type="mesh",
                    mesh=key,
                    group="2" if c == "0" else "3",
                    contype=c,
                    conaffinity=c,
                    rgba=colour[n],
                )
    con = ET.SubElement(root, "contact")
    for n in names:
        ET.SubElement(con, "exclude", body1="object_piano_base", body2=f"object_{n}")
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="reference_initial", qpos=numbers(np.zeros(88)))
    ET.indent(root)
    ET.ElementTree(root).write(demo / "scene.xml", encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(demo / "scene.xml"))
    structure = dict(
        bodies={n: dict(parts[n]) for n in parts},
        roots=[],
        fixed_bodies={"piano_base": {}},
        joints=joints,
        scoring_parts=names,
        validation=dict(max_fk_position_m=1e-6, max_fk_rotation_deg=1e-3, max_table_penetration_m=0.01),
    )
    env = {k: json.loads(json.dumps(ex["environment"][k])) for k in ("table", "floor")}
    env["table"].update(
        pos_m=[*table["center_xy_m"], TABLE - 0.01],
        quat_wxyz=[1.0, 0.0, 0.0, 0.0],
        shape="box",
        size_m=[*table["size_xy_m"], 0.02],
        basis="Piano stand",
    )
    order = list(parts)
    write_json(
        demo / "scene.json",
        dict(
            environment=env,
            interaction_objects={
                "piano": dict(
                    root=dict(part="piano_base", body="object_piano_base", joint="", motion="fixed"),
                    parts={n: f"object_{n}" for n in order},
                    joints={
                        j: {**v, "mjcf_name": f"object_{j}", "reference_key": f"joint_{j}_rad"}
                        for j, v in joints.items()
                    },
                )
            },
            scoring_parts=names,
            parts=parts,
            resources=resources,
            settings=settings,
            compiled=compiled_parameters(model, structure),
            parameter_sources=dict(fields={}, evidence="spike"),
            recipe=dict(dataset="piano", profile=midi.stem),
            inputs={},
        ),
    )

    # ---------- hands: the resting robot hand shape carried by the planned wrist, with planned fingertips ----------
    cfg = OmegaConf.to_container(OmegaConf.load(LEAN / "conf/robot/vw_free_sharpa_wave.yaml"), resolve=False)
    frames = cfg["representations"]["mjcf"]["semantics"]["mano21_tracking_frames"]
    KP = ["wrist"] + [
        f"{f}_{j}" for f in F for j in (("cmc", "mcp", "ip", "tip") if f == "thumb" else ("mcp", "pip", "dip", "tip"))
    ]
    TIPV = dict(right=[766, 327, 442, 576, 691], left=[766, 332, 442, 578, 694])
    NATIVE = np.argsort([0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20])
    rm = mujoco.MjModel.from_xml_path(str(EX / "robot/robot.xml"))
    rd = mujoco.MjData(rm)
    arrays = {"time_s": np.arange(T) / 30.0}
    exa = np.load(EX / "demo/reference.npz")
    for side in ("left", "right"):
        c = cfg["components"][f"{side}_hand"]
        r0 = rest[side]
        q = rm.joint(f"{side}_wrist_joint").qposadr[0]
        rd.qpos[q : q + 7] = [*r0["wrist_pos"], *r0["wrist_quat"]]
        for n, v in r0["q"].items():
            rd.qpos[rm.joint(n).qposadr[0]] = v
        mujoco.mj_kinematics(rm, rd)
        Rw = R.from_quat(r0["wrist_quat"], scalar_first=True)
        Roff = R.from_quat(c["wrist_orientation_offset_wxyz"], scalar_first=True)
        Rm = Rw * Roff.inv()
        pts = []
        for n in KP:
            fr = frames[f"{side}_hand"][n]
            if n == "wrist":
                pts.append(np.array(r0["wrist_pos"]) - Rm.apply(c["wrist_position_offset_xyz"]))
                continue
            b = rd.body(fr["body"])
            pts.append(b.xpos + b.xmat.reshape(3, 3) @ np.array(fr["xyz"]))
        shape = np.array(pts) - r0["wrist_pos"]
        H = plan["hands"][side]
        kp = H["wrist"][:, None] + shape[None]
        kp[:, [KP.index(f"{f}_tip") for f in F]] = H["tips"]
        arrays[f"{side}_joints_m"] = kp[:, NATIVE]
        arrays[f"{side}_mano_trans"] = kp[:, 0].copy()
        mq = np.zeros((T, 16, 4))
        mq[..., 0] = 1
        mq[:, 0] = Rm.as_quat(scalar_first=True)
        arrays[f"{side}_mano_quat"] = mq
        arrays[f"{side}_mano_shape"] = exa[f"{side}_mano_shape"]
        arrays[f"{side}_faces"] = exa[f"{side}_faces"]
        # stand-in skin (display only): the example hand moved rigidly onto this wrist
        v0 = (
            R.from_quat(exa[f"{side}_mano_quat"][0, 0], scalar_first=True)
            .inv()
            .apply(exa[f"{side}_vertices_m"][0] - exa[f"{side}_mano_trans"][0])
        )
        arrays[f"{side}_vertices_m"] = Rm.apply(v0)[None] + kp[:, :1]
        # LEAN reads the fingertips from these skin vertices (import.fingertip_keypoints=surface)
        arrays[f"{side}_vertices_m"][:, TIPV[side]] = H["tips"]
    th = plan["theta"]
    quat = np.zeros((T, 89, 4))
    quat[:, 0, 0] = 1
    quat[:, 1:, 0] = np.cos(th / 2)
    quat[:, 1:, 2] = np.sin(th / 2)
    arrays["part_pos_m"] = np.repeat(np.array([pos[n] for n in order])[None], T, 0)
    arrays["part_quat_wxyz"] = quat
    for k, n in enumerate(names):
        arrays[f"joint_{n}_hinge_rad"] = th[:, k]
    np.savez_compressed(demo / "reference.npz", **arrays)
    ref = json.load(open(EX / "demo/reference.json"))
    write_json(
        demo / "reference.json",
        dict(
            dataset="piano",
            profile="p" + midi.stem,
            task=dict(hand_sides=["left", "right"]),
            reference_hz=30.0,
            duration_s=float(arrays["time_s"][-1]),
            coordinates=ref["coordinates"],
            quaternion_convention=ref["quaternion_convention"],
            mano=ref["mano"],
            object_geometry=dict(part_order=order, object_scales={n: 1.0 for n in order}),
            sampling=dict(frequency_hz=30.0),
            processing=dict(version="h2r-processing-v1", reference_variant="unfiltered"),
            source=dict(midi=midi.name),
        ),
    )
    write_json(
        demo / "readiness.json",
        dict(format="h2r-processing-v1", ready=True, reasons=[], warnings=["synthetic piano demo"]),
    )
    seal_demo(
        demo,
        content_hash(
            dict(
                midi=midi.read_bytes().hex(),
                theta=float(th.sum()),
                tips=float(sum(plan["hands"][s]["tips"].sum() for s in ("left", "right"))),
            )
        ),
    )
    prepare_task(demo, EX / "robot", out / "task")


if __name__ == "__main__":
    package(Path(sys.argv[1]))
