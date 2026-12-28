"""Film a recorded performance."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import mujoco
import numpy as np

CAMERA = dict(lookat=(-0.2, 0.0, 0.55), distance=4.3, azimuth=180, elevation=-16)
BLUE, RED = [0.10, 0.45, 1, 1], [0.92, 0.22, 0.15, 1]  # a key that is down and should be, and one that should not


def video(path, model, Q, fps, wav=None, size=(1280, 720), camera=CAMERA, piano=None, seconds=None):
    """Q: recorded joint positions at fps. piano: that player's result, to colour the keys."""
    m, d = model, mujoco.MjData(model)
    w, h = size
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, m.vis.global_.offwidth), max(h, m.vis.global_.offheight)
    r = mujoco.Renderer(m, h, w)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (
        camera[k] for k in ("lookat", "distance", "azimuth", "elevation")
    )
    keys = [m.geom(f"piano/key_{k:02d}_visual").id for k in range(88)] if piano else []
    paint = m.geom_rgba.copy()
    out = imageio_ffmpeg.write_frames(
        str(path),
        size,
        fps=fps,
        codec="libx264",
        quality=None,
        bitrate=None,
        macro_block_size=2,
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"] + (["-shortest"] if wav else []),
        audio_path=str(wav) if wav else None,
        audio_codec="aac" if wav else None,
    )
    out.send(None)
    for i, q in enumerate(Q[: int(seconds * fps)] if seconds else Q):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_camlight(m, d)
        m.geom_rgba[:] = paint
        if piano:
            t = i / fps
            for k, on, off in piano["heard"]:
                if on <= t < off:
                    ok = any(p == k and abs(a - on) <= 0.1 for p, a in piano["want"])
                    m.geom_rgba[keys[k]] = BLUE if ok else RED
        r.update_scene(d, cam, opt)
        out.send(np.ascontiguousarray(r.render()))
    m.geom_rgba[:] = paint
    out.close()
    r.close()
