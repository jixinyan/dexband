"""Plan a song and run the upstream tools on it, each in its own environment: h2r-bench packs the task folder, then
LeanRetarget does import, postprocess, Lean IK and iLQR action retargeting."""

import os
import pickle
import re
import subprocess
import time

from ..paths import H2R, LEAN, REPO, need
from ..robot import REST
from .plan import make_plan

GEOMETRY = "kinematic.method.objective.geometry"
# The planned fingertips matter, the rest of the planned hand is only a resting shape carried along.
WEIGHTS = [
    f"{GEOMETRY}.weight=4000",
    *(
        f"{GEOMETRY}.term_weighting.{f}.{k}={v}"
        for f in ("thumb", "index", "middle", "ring", "pinky")
        for k, v in (("a", 0.0), ("b", 1.0))
    ),
    f"{GEOMETRY}.term_weighting.wrist.a=0.0",
    f"{GEOMETRY}.node_weighting.manual_weights.wrist=0.05",
    f"{GEOMETRY}.node_weighting.manual_weights.index_mcp=0.05",
    f"{GEOMETRY}.node_weighting.manual_weights.pinky_mcp=0.05",
]


def package(song):
    """song/score.mid -> song/plan.pkl (planned hands) and song/task (the folder LeanRetarget imports)."""
    pickle.dump(make_plan(str(song / "score.mid"), REST), open(song / "plan.pkl", "wb"))
    python = need(H2R / ".venv/bin/python", "run scripts/setup.sh first")
    subprocess.run(
        [str(python), "-m", "dexband.piano.task", str(song)], env=dict(os.environ, PYTHONPATH=str(REPO)), check=True
    )


def stage(name, out, args, gpu):
    log = out / f"{name}.log"
    exe = need(LEAN / ".venv/bin/leanretarget", "run scripts/setup.sh first")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
    t = time.time()
    with open(log, "w") as f:
        r = subprocess.run(
            [str(exe), name, *args, f"hydra.run.dir={out / name}"],
            cwd=LEAN,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    found = re.findall(r"\] - artifact: (.*)", log.read_text())
    if r.returncode or not found:
        raise SystemExit(f"LeanRetarget {name} failed, see {log}")
    print(f"  LeanRetarget {name}: {time.time() - t:.0f} s", flush=True)
    return found[-1].strip()


def retarget(song, gpu=0):
    """song: a folder filled by package(). Leaves the path of the action artifact in song/lean/action.path."""
    out = song / "lean"
    out.mkdir(exist_ok=True)
    a = stage("import", out, ["--task", str(song / "task")], gpu)
    a = stage("postprocess", out, ["--input", a, "postprocess.candidate_count_per_part=64"], gpu)
    a = stage("kinematic", out, ["--input", a, *WEIGHTS], gpu)
    a = stage("action", out, ["--input", a], gpu)
    (out / "action.path").write_text(a)
