"""Contact physics. Needs `scripts/setup.sh` and `dexband setup`; skipped otherwise."""

import numpy as np
import pytest
import torch

from dexband import band
from dexband.drums import play as drums
from dexband.guitar import play as guitar
from dexband.paths import PIANIST_XML, POLICY

pytestmark = pytest.mark.skipif(not all(p.exists() for p in band.SCENE.values()), reason="run `dexband setup` first")


def test_drummer_plays_a_rock_beat():
    beat = [(0.5 * i, p, 90) for i, p in enumerate(("kick", "snare") * 4)] + [(0.25 * i, "hhc", 80) for i in range(16)]
    assert drums.play(sorted(beat), 4.0)["f1_50"] > 0.95


def test_guitarist_plays_a_scale():
    notes = [(p, 0.4 * i, 0.4 * i + 0.35, 0.7) for i, p in enumerate((52, 54, 55, 57, 59))]
    assert guitar.play(notes)["f1_50"] > 0.85


def test_a_silent_robot_scores_nothing():
    """The score comes from contacts, not from the plan: with the picking hand frozen nothing is heard."""
    G = guitar.Guitar()
    ev, _, _ = guitar.tab.solve([(52, 0.0, 0.4, 0.7), (54, 0.5, 0.9, 0.7)])
    tr = guitar.trajectories(ev, [(52, 0.0, 0.4, 0.7), (54, 0.5, 0.9, 0.7)], 200)
    Q, _, _ = G.ik(tr)
    assert guitar.hear(G.play(np.repeat(Q[:1], len(Q), 0), tr))[0] == []


def test_joining_the_scenes_changes_no_physics():
    W = band.World(band.SCENE)
    from dexband.drums.play import Drummer
    from dexband.piano.reference import model

    for role, m in (("piano", model()), ("drums", Drummer().m), ("guitar", guitar.Guitar().m)):
        W.bind(role, m)
        assert W.check[role] == []
    assert PIANIST_XML.exists() and W.m.nv == 334


def test_policy_weights_load_and_stay_bounded():
    from dexband.piano.ppo import Agent

    sd = torch.load(POLICY, map_location="cpu", weights_only=True)
    assert sd.pop("sc").shape == (2,)
    agent = Agent(sd["norm.m"].numel(), sd["log_std"].numel())
    agent.load_state_dict(sd)
    a = agent.act(torch.zeros(1, sd["norm.m"].numel()))
    assert a.shape == (1, 58) and torch.isfinite(a).all() and a.abs().max() <= 1
