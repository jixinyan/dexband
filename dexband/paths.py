"""Where things are. Everything can be moved with two environment variables."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
DEPS = Path(os.environ.get("DEXBAND_DEPS", REPO / "third_party")).resolve()  # filled by scripts/setup.sh
WORK = Path(os.environ.get("DEXBAND_WORK", REPO / "work")).resolve()  # everything dexband writes

LEAN = DEPS / "lean-retarget"
H2R = DEPS / "h2r-bench"
EXAMPLE = LEAN / "examples/oakink2_test_tubes"  # the Sharpa robot and a demo to copy the file format from
G1 = str(DEPS / "mjlab/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml")

BASE = WORK / "base"  # scenes that do not depend on the song, made by `dexband setup`
HANDS_XML = BASE / "task/scene.xml"  # two free Sharpa hands and a piano
PIANIST_XML = BASE / "seated/scene.xml"  # a seated G1 with those hands at the piano
POLICY = DATA / "piano_residual.pt"


def need(path, hint="run `dexband setup` first"):
    if not Path(path).exists():
        raise SystemExit(f"{path} is missing: {hint}")
    return path
