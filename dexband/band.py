"""The whole band in one physics world: three robots, a piano, a drum kit and a guitar in a single MjModel at 1800 Hz."""

import threading
import time
import traceback
from multiprocessing import get_context

import mujoco
import numpy as np

from .drums import play as drummer
from .drums.scene import KIT_XML
from .guitar import play as guitarist
from .guitar.model import GUITAR_XML
from .keys import TABLE
from .paths import PIANIST_XML, POLICY, need
from .piano import play as pianist_play
from .piano import reference as pianist

HZ, FPS = 1800, 60  # physics rate, rate at which the world is recorded
RATE = dict(piano=600, drums=900, guitar=600)  # what each controller was built for
SCENE = dict(piano=PIANIST_XML, drums=KIT_XML, guitar=GUITAR_XML)
# where each player sits: position of its pelvis on the stage and the direction it faces (degrees, 0 = towards the audience at +x)
PLACE = {"drums": ((-1.47, 0.0), 0), "piano": ((0.54, -1.16), 116), "guitar": ((0.44, 0.80), -34)}
V = mujoco.mjtGeom


def yaw(a):
    return [np.cos(np.radians(a) / 2), 0, 0, np.sin(np.radians(a) / 2)]


def lowest(m, d, names):
    z = 9
    for g in range(m.ngeom):
        b = m.body(m.geom_bodyid[g]).name
        if b in names and m.geom_dataid[g] >= 0:
            me = m.geom_dataid[g]
            a = m.mesh_vertadr[me]
            v = m.mesh_vert[a : a + m.mesh_vertnum[me]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            z = min(z, v[:, 2].min())
    return z


def stage(scenes, w=1920, h=1080):
    """One MjModel with every player's scene on it, physics unchanged, plus a floor, light, a piano case and stools."""
    s = mujoco.MjSpec()
    s.visual.global_.offwidth, s.visual.global_.offheight, s.visual.global_.fovy = w, h, 34
    s.visual.quality.shadowsize = 8192
    s.visual.quality.offsamples = 8
    s.visual.headlight.ambient = [0.30] * 3
    s.visual.headlight.diffuse = [0.26] * 3
    s.visual.headlight.specular = [0.08] * 3
    s.stat.extent = 3.0
    s.stat.center = [0, 0, 0.7]
    s.visual.map.znear = 0.01
    s.visual.map.zfar = 40
    s.visual.map.shadowclip = 3
    s.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.83, 0.88],
        rgb2=[0.93, 0.94, 0.96],
        width=512,
        height=3072,
    )
    s.visual.rgba.haze = [0.93, 0.94, 0.96, 1]

    def mat(n, c, refl=0.0, spec=0.3, sh=0.4):
        s.add_material(name=n, rgba=[*c, 1], reflectance=refl, specular=spec, shininess=sh)

    mat("m_floor", (0.80, 0.81, 0.83), 0.06)
    mat("m_lacquer", (0.06, 0.06, 0.07), 0.1, 0.8, 0.8)
    mat("m_seat", (0.16, 0.16, 0.18), 0, 0.2)
    mat("m_metal", (0.55, 0.56, 0.58), 0, 0.8, 0.7)
    mat("m_rug", (0.36, 0.20, 0.20), 0, 0.05)
    wb = s.worldbody

    def box(parent, t, size, pos, mt):
        parent.add_geom(type=t, size=size, pos=pos, material=mt, contype=0, conaffinity=0, group=2, mass=0)

    box(wb, V.mjGEOM_BOX, [12, 12, 0.05], [0, 0, -0.05], "m_floor")
    box(wb, V.mjGEOM_CYLINDER, [2.35, 0.003, 0], [-0.25, 0, 0.003], "m_rug")
    for p, dr, c in (((3.0, 1.8, 3.6), (-0.62, -0.38, -0.75), 0.55), ((1.0, -3.0, 3.0), (-0.2, 0.65, -0.7), 0.22)):
        l = wb.add_light(pos=p, dir=dr, castshadow=c > 0.3)
        l.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        l.diffuse = [c] * 3
        l.specular = [0.12] * 3
    for role, xml in scenes.items():
        m0 = mujoco.MjModel.from_xml_path(str(xml))
        d0 = mujoco.MjData(m0)
        mujoco.mj_forward(m0, d0)
        foot = lowest(m0, d0, {"left_ankle_roll_link", "right_ankle_roll_link"})
        P = d0.body("pelvis").xpos.copy()
        X = d0.body("pelvis").xmat.reshape(3, 3)[:, 0]
        face = np.degrees(np.arctan2(X[1], X[0]))
        c = pianist.spec() if role == "piano" else mujoco.MjSpec.from_file(str(xml))
        for t in list(c.textures):
            if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                c.delete(t)
        plain = mujoco.MjSpec()
        for k in ("timestep", "iterations", "impratio", "integrator", "cone"):  # the joint world has its own, set below
            setattr(c.option, k, getattr(plain.option, k))
        c.nkey = plain.nkey
        for x in list(c.lights) + list(c.cameras) + list(c.sensors) + list(c.keys):
            c.delete(x)
        for b in c.bodies:
            for g in list(b.geoms):
                if g.name == "table":
                    g.rgba = [0, 0, 0, 0]
                    g.material = ""  # the invisible key bed stays solid
                elif g.type == V.mjGEOM_PLANE or g.name == "floor":
                    c.delete(g)
        foot = 0.0 if role == "drums" else foot  # the drummer's feet rest on pedals, its own floor is already at 0
        if role == "piano":  # cabinet and stool, as on the solo stage
            for t, n in (((0.06, 0.06, 0.07), "p_lac"), ((0.16, 0.16, 0.18), "p_seat"), ((0.55, 0.56, 0.58), "p_met")):
                c.add_material(name=n, rgba=[*t, 1], specular=0.5, shininess=0.6)
            w0 = c.worldbody
            top = TABLE - 0.001
            seat = lowest(
                m0,
                d0,
                {"pelvis", "left_hip_yaw_link", "right_hip_yaw_link", "left_hip_roll_link", "right_hip_roll_link"},
            )
            box(w0, V.mjGEOM_BOX, [0.20, 0.68, 0.035], [-0.02, 0, top - 0.035], "p_lac")
            box(w0, V.mjGEOM_BOX, [0.10, 0.68, (top + 0.06 - foot) / 2], [-0.30, 0, (top + 0.06 + foot) / 2], "p_lac")
            for y in (-0.66, 0.66):
                box(
                    w0,
                    V.mjGEOM_BOX,
                    [0.025, 0.02, (top - 0.07 - foot) / 2],
                    [0.14, y, (top - 0.07 + foot) / 2],
                    "p_lac",
                )
                box(w0, V.mjGEOM_BOX, [0.20, 0.02, 0.035], [-0.02, y, top + 0.035], "p_lac")
            box(w0, V.mjGEOM_BOX, [0.15, 0.20, 0.022], [P[0] + 0.03, P[1], seat - 0.022], "p_seat")
            for sx in (-1, 1):
                for sy in (-1, 1):
                    box(
                        w0,
                        V.mjGEOM_CYLINDER,
                        [0.012, (seat - 0.044 - foot) / 2, 0],
                        [P[0] + 0.03 + 0.125 * sx, P[1] + 0.175 * sy, (seat - 0.044 + foot) / 2],
                        "p_met",
                    )
        if role == "guitar":
            for t, n in (((0.16, 0.16, 0.18), "g_seat"), ((0.55, 0.56, 0.58), "g_met")):
                c.add_material(name=n, rgba=[*t, 1], specular=0.5, shininess=0.6)
            seat = lowest(
                m0,
                d0,
                {"pelvis", "left_hip_yaw_link", "right_hip_yaw_link", "left_hip_roll_link", "right_hip_roll_link"},
            )
            box(c.worldbody, V.mjGEOM_CYLINDER, [0.15, 0.02, 0], [P[0], P[1], seat - 0.02], "g_seat")
            box(
                c.worldbody,
                V.mjGEOM_CYLINDER,
                [0.022, (seat - 0.04 - foot) / 2, 0],
                [P[0], P[1], (seat - 0.04 + foot) / 2],
                "g_met",
            )
            box(c.worldbody, V.mjGEOM_CYLINDER, [0.16, 0.01, 0], [P[0], P[1], foot + 0.01], "g_met")
        (x, y), a = PLACE[role]
        a -= face
        R = np.array([[np.cos(np.radians(a)), -np.sin(np.radians(a))], [np.sin(np.radians(a)), np.cos(np.radians(a))]])
        o = np.array([x, y]) - R @ P[:2]
        f = wb.add_frame(pos=[*o, -foot], quat=yaw(a))
        s.attach(c, prefix=role + "/", frame=f)
    wb.add_geom(name="stage_floor", type=V.mjGEOM_PLANE, size=[12, 12, 0.1], group=4)
    o = s.option
    o.timestep = 1 / HZ
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    o.impratio = 10
    o.iterations = 30
    o.ls_iterations = 50
    return s.compile()


class World:
    """Steps the shared model. Every controller runs in its own thread on a private model of its own scene and calls step():
    its commands go to the shared world, all robots advance together, and it gets the shared world's state back. The private
    model only serves as its sensor (contacts, body poses)."""

    def __init__(s, scenes):
        s.m = stage(scenes)
        s.d = mujoco.MjData(s.m)
        m = s.m
        s.roles = list(scenes)
        s.per = {r: HZ // RATE[r] for r in s.roles}
        s.ready = {r: threading.Semaphore(0) for r in s.roles}
        s.go = {r: threading.Semaphore(0) for r in s.roles}
        s.box, s.over, s.maps, s.check = {}, set(), {}, {}
        root = np.array(
            [next((i for i, r in enumerate(s.roles) if m.body(b).name.startswith(r + "/")), -1) for b in range(m.nbody)]
        )
        s.own = root[m.geom_bodyid]
        s.table = {r: [g for g in range(m.ngeom) if m.geom(g).name.startswith(r + "/")] for r in s.roles}
        for i, r in enumerate(s.roles):
            for g in s.table[r]:
                s.own[g] = i
        s.cross, s.Q, s.k, s.ncon = {}, [], 0, 0

    def bind(s, r, mi):
        """Index maps private model -> joint world (same order inside each robot), and a check that the merge changed no physical parameter."""
        m = s.m
        J = [j for j in range(m.njnt) if m.joint(j).name.startswith(r + "/")]
        A = [a for a in range(m.nu) if m.actuator_trnid[a, 0] in set(J)]
        Bd = [b for b in range(m.nbody) if m.body(b).name.startswith(r + "/")]
        assert len(J) == mi.njnt == mi.nq == mi.nv and len(A) == mi.nu and len(Bd) == mi.nbody - 1, r
        q, v = m.jnt_qposadr[J], m.jnt_dofadr[J]
        s.maps[r] = (q, v, np.array(A))
        bad = []

        def same(n, a, b):
            e = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max(initial=0))
            bad.append((n, e)) if e > 1e-6 else None

        for n in ("jnt_axis", "jnt_range", "jnt_stiffness", "jnt_actfrcrange"):
            same(n, getattr(m, n)[J], getattr(mi, n))
        for n in ("dof_damping", "dof_armature", "dof_frictionloss"):
            same(n, getattr(m, n)[v], getattr(mi, n))
        for n in ("body_mass", "body_inertia", "body_ipos"):
            same(n, getattr(m, n)[Bd], getattr(mi, n)[1:])
        for n in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange", "actuator_gear"):
            same(n, getattr(m, n)[A], getattr(mi, n))
        ga = [g for g in range(m.ngeom) if m.geom_bodyid[g] in set(Bd) and m.geom_contype[g]]
        gb = [g for g in range(mi.ngeom) if mi.geom_bodyid[g] > 0 and mi.geom_contype[g]]
        assert len(ga) == len(gb), (r, "colliding geoms", len(ga), len(gb))
        for n in (
            "geom_contype",
            "geom_conaffinity",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
            "geom_size",
            "geom_margin",
            "geom_condim",
        ):
            same(n, getattr(m, n)[ga], getattr(mi, n)[gb])
        s.check[r] = bad

    def step(s, r, m, d):
        s.box[r] = (m, d)
        s.ready[r].release()
        s.go[r].acquire()

    def finish(s, r):
        s.over.add(r)
        s.ready[r].release()

    def run(s):
        due = {r: 0 for r in s.roles}
        live = set(s.roles)
        t0 = None
        m, d = s.m, s.d
        while live:
            for r in list(live):
                if due[r] != s.k:
                    continue
                s.ready[r].acquire()
                if r in s.over:
                    live.discard(r)
                    continue
                mi, di = s.box[r]
                if r not in s.maps:
                    s.bind(r, mi)
                    q, v, a = s.maps[r]
                    d.qpos[q] = di.qpos
                    d.qvel[v] = di.qvel
                q, v, a = s.maps[r]
                d.ctrl[a] = di.ctrl
                d.qfrc_applied[v] = di.qfrc_applied
                mujoco.mj_forward(
                    mi, di
                )  # what mj_step would have shown this controller: contacts and forces at this instant
            if not live:
                break
            t0 = t0 or time.time()
            if s.k % (HZ // FPS) == 0:
                s.Q.append(d.qpos.copy())
            mujoco.mj_step(m, d)
            s.k += 1
            s.ncon = max(s.ncon, d.ncon)
            if d.ncon:
                g = d.contact.geom
                o = s.own[g]
                x = (o[:, 0] != o[:, 1]) & (o.min(1) >= 0)
                for c in np.flatnonzero(x):
                    key = tuple(sorted(m.body(m.geom_bodyid[z]).name for z in g[c]))
                    s.cross[key] = s.cross.get(key, 0) + 1
            for r in live:
                if due[r] + s.per[r] == s.k:
                    q, v, _ = s.maps[r]
                    mi, di = s.box[r]
                    di.qpos[:] = d.qpos[q]
                    di.qvel[:] = d.qvel[v]
                    di.time = s.k / HZ
                    due[r] = s.k
                    s.go[r].release()
        s.wall = time.time() - (t0 or time.time())


def perform(parts, song=None, policy=POLICY, log=print):
    """parts: {"piano": notes, "guitar": notes, "drums": notes}, any subset; song: the prepared piano folder.
    Returns {"world": World, role: result of that player}."""
    roles = [r for r in ("drums", "piano", "guitar") if parts.get(r)]
    W = World({r: need(SCENE[r]) for r in roles})
    log(f"one world: {W.m.nbody} bodies, {W.m.nv} degrees of freedom, {W.m.nu} actuators, {HZ} Hz")
    lean = 0.0
    if "guitar" in roles:  # five solo rehearsals, the best setting goes on stage
        with get_context("spawn").Pool(5) as pool:
            lean = -max(
                pool.starmap(guitarist.rehearse, [(parts["guitar"], x) for x in (0.0, 0.0005, 0.001, 0.0015, 0.002)])
            )[1]
    out = {"world": W}

    def go(r):
        def step(m, d):
            W.step(r, m, d)

        try:
            if r == "piano":
                out[r] = pianist_play.play(song, policy, step)
            elif r == "drums":
                out[r] = drummer.play(parts[r], max(n[0] for n in parts[r]), step)
            else:
                out[r] = guitarist.play(parts[r], cf=dict(guitarist.CF, away=lean), step=step)
        except Exception:
            traceback.print_exc()
        finally:
            W.finish(r)

    threads = [threading.Thread(target=go, args=(r,), daemon=True) for r in roles]
    [t.start() for t in threads]
    W.run()
    [t.join() for t in threads]
    changed = {r: v for r, v in W.check.items() if v}
    assert not changed, f"joining the scenes changed physical parameters: {changed}"
    log(f"simulated {W.k / HZ:.1f} s in {W.wall:.0f} s; contacts between robots: {W.cross or 'none'}")
    for r in roles:
        if r in out:
            log(f"  {r:6s} F1 {out[r]['f1_50']:.3f} (right note within 50 ms)")
    return out
