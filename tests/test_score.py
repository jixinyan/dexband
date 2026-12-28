"""Checks that need no GPU and no third-party checkout."""

import mido
import numpy as np
import pytest

from dexband import audio, midi
from dexband.drums import play as drums
from dexband.guitar import play as guitar
from dexband.guitar import tab
from dexband.guitar.model import NF, OPEN, fret_u
from dexband.keys import is_black, key_y
from dexband.piano import arrange, plan
from dexband.piano.listen import f1, match
from dexband.robot import REST


@pytest.fixture
def song(tmp_path):
    """Two bars: a tune on the piano, open chords on the guitar, a beat; the tempo doubles after the first bar."""
    f = mido.MidiFile(ticks_per_beat=480)
    lead = mido.MidiTrack(
        [mido.MetaMessage("set_tempo", tempo=1_000_000), mido.MetaMessage("set_tempo", tempo=500_000, time=4 * 480)]
    )
    f.tracks.append(lead)
    for channel, program, pitches in ((0, 0, (72, 74, 76, 77)), (1, 25, (50, 57, 62, 66)), (9, 0, (36, 42, 38, 42))):
        t = mido.MidiTrack()
        if channel != 9:
            t.append(mido.Message("program_change", channel=channel, program=program))
        for _ in range(2):
            for p in pitches:
                t.append(mido.Message("note_on", channel=channel, note=p, velocity=90))
                t.append(mido.Message("note_off", channel=channel, note=p, time=480))
        f.tracks.append(t)
    f.save(tmp_path / "song.mid")
    return tmp_path / "song.mid"


def test_parts_follow_programs_and_tempo(song):
    p = midi.parts(song)
    assert [len(p[r]) for r in ("piano", "guitar", "drums")] == [8, 8, 8]
    on = [a for _, a, _ in p["piano"]]
    assert np.allclose(on, [0, 1, 2, 3, 4, 4.5, 5, 5.5])
    assert {q for q, *_ in p["guitar"]} == {50, 57, 62, 66}
    assert {d for _, d, _ in p["drums"]} == {"kick", "hhc", "snare"}


def test_excerpt_starts_at_zero(song):
    p = midi.parts(song, start=4.0, seconds=1.0)
    assert np.allclose([a for _, a, _ in p["piano"]], [0, 0.5])


def test_white_keys_are_evenly_spaced():
    assert np.allclose(np.diff(key_y[~is_black]), 0.0235)


def test_arranger_never_asks_a_hand_for_more_than_it_has():
    rng = np.random.default_rng(0)
    notes = sorted(
        {(int(k), round(float(t), 1)) for k, t in zip(rng.integers(20, 70, 200), rng.uniform(0, 10, 200))},
        key=lambda n: n[1],
    )
    kept, drop = arrange.arrange([(k, t, t + 0.3) for k, t in notes])
    assert len(kept) + len(drop) == len(notes)
    for h in (0, 1):
        for t in {n[2] for n in kept if n[0] == h}:
            chord = [n[1] for n in kept if n[0] == h and n[2] == t]
            assert len(chord) <= 5 and np.ptp(key_y[chord]) <= arrange.SPAN + 1e-9


def test_plan_puts_the_right_finger_on_the_key_in_time(tmp_path):
    kept, _ = arrange.arrange([(39 + k, 0.5 * i, 0.5 * i + 0.4) for i, k in enumerate((0, 2, 4, 5, 7))])
    arrange.write(kept, tmp_path / "s.mid")
    p = plan.make_plan(str(tmp_path / "s.mid"), REST)
    for (h, k, on, _), f in zip(p["notes"], p["finger"]):
        tip = p["hands"][("left", "right")[h]]["tips"][int(round((on + 0.05) * 30)), f]
        assert abs(tip[1] - key_y[k]) < 0.004


def test_tablature_is_playable_and_complete():
    notes = [(p, 0.25 * i, 0.25 * i + 0.2, 0.7) for i, p in enumerate((40, 47, 52, 55, 59, 64, 67, 71))]
    ev, drop, _ = tab.solve(notes)
    assert not drop
    for e in ev:
        for string, fret, finger, n in e["notes"]:
            assert OPEN[string] + fret == notes[n][0] and 0 <= fret <= NF
            assert (finger == -1) == (fret == 0)
    assert abs(float(fret_u(12)) - 0.324) < 1e-9  # the octave is half the string


def test_scores_count_missing_extra_and_late_notes():
    want = [(40, 1.0), (42, 2.0), (44, 3.0)]
    heard = [(40, 1.01, 1.5), (42, 2.2, 2.5), (50, 3.0, 3.2)]
    assert match(want, heard, 0.05) == (1, 3, 3)
    assert f1(1, 3, 3) == pytest.approx(1 / 3)
    assert drums.score([(1.0, "snare")], [(1.02, "snare"), (1.5, "snare")], 0.05)["F1"] == pytest.approx(2 / 3)
    assert guitar.score([(60, 1.0)], [(60, 1.02)])["f1_50"] == 1.0


def test_sound_starts_when_the_note_does():
    x = audio.piano([(48, 0.5, 1.0)], 2.0)
    loud = np.flatnonzero(np.abs(x) > 0.05 * np.abs(x).max())
    assert abs(loud[0] / audio.SR - 0.5) < 0.01
    y = audio.drums([("snare", 0.5, 1.0)], 1.0)
    assert np.abs(y[: int(0.499 * audio.SR)]).max() == 0 and np.abs(y).max() > 0.1
