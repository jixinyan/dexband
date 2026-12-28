"""dexband setup | prepare | play"""

import argparse
import pickle
from pathlib import Path

from .paths import BASE, HANDS_XML, PIANIST_XML, POLICY, WORK


def setup(a):
    """Build the scenes that do not depend on the song and find the drummer's strike postures (about fifteen seconds)."""
    from .drums import pose
    from .guitar import model as guitar
    from .midi import single_note
    from .piano import lean, seated

    BASE.mkdir(parents=True, exist_ok=True)
    single_note(BASE / "score.mid")
    lean.package(BASE)
    seated.build(HANDS_XML, PIANIST_XML)
    guitar.build()
    pose.find()
    print("ready:", BASE)


def prepare(notes, name, gpu=0):
    """Piano part -> two-hand score -> planned hands -> LeanRetarget -> open-loop controller tables. Done once per song."""
    from .piano import arrange, lean, reference

    song = WORK / "songs" / name
    kept, drop = arrange.prepare(notes, song)
    print(f"piano: {len(kept)} notes, {len(drop)} dropped because two hands cannot reach them")
    lean.package(song)
    lean.retarget(song, gpu)
    r = reference.reference(song)
    print(f"  arm inverse kinematics: worst wrist error {1e3 * r['ik']:.2f} mm")
    return song


def prepare_cmd(a):
    from .midi import parts

    for f in a.midi:
        prepare(parts(f, a.start, a.seconds)["piano"], Path(f).stem, a.gpu)


def play(a):
    from . import audio, band, render
    from .midi import parts

    name = Path(a.midi).stem
    P = {r: n for r, n in parts(a.midi, a.start, a.seconds).items() if n and (not a.only or r in a.only)}
    if not P:
        raise SystemExit("no notes for the chosen players in this file")
    print(name, {r: len(n) for r, n in P.items()}, "notes")
    song = WORK / "songs" / name
    if "piano" in P and not (a.reuse and (song / "reference.pkl").exists()):
        song = prepare(P["piano"], name, a.gpu)
    policy = None if a.open_loop or "piano" not in P else a.policy
    if policy and not Path(policy).exists():
        print(f"no policy weights at {policy}: the piano plays open loop")
        policy = None
    out = band.perform(P, song, policy)
    W = out["world"]
    result = {r: out[r] for r in P if r in out} | dict(Q=W.Q, fps=band.FPS)
    dst = Path(a.out or WORK / f"{name}.mp4")
    dst.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(result, open(dst.with_suffix(".pkl"), "wb"))
    seconds = len(W.Q) / band.FPS
    wav = dst.with_suffix(".wav")
    audio.save(wav, audio.mix(result, seconds))
    if not a.no_video:
        render.video(dst, W.m, W.Q[::2], band.FPS // 2, wav, piano=result.get("piano"))
        print("video:", dst)
    print("sound:", wav)


def main():
    p = argparse.ArgumentParser(prog="dexband", description="Dexterous humanoid robots play a MIDI file.")
    s = p.add_subparsers(required=True)
    q = s.add_parser("setup", help="build the scenes, once")
    q.set_defaults(run=setup)

    def common(q):
        q.add_argument("--start", type=float, default=0.0, help="start of the excerpt, s")
        q.add_argument("--seconds", type=float, default=1e9, help="length of the excerpt, s")
        q.add_argument("--gpu", type=int, default=0, help="GPU for LeanRetarget")

    q = s.add_parser("prepare", help="plan and retarget the piano part only, for example of training songs")
    q.add_argument("midi", nargs="+")
    common(q)
    q.set_defaults(run=prepare_cmd)
    q = s.add_parser("play", help="play a MIDI file and film it")
    q.add_argument("midi")
    common(q)
    q.add_argument("--only", nargs="+", choices=["piano", "guitar", "drums"], help="leave the other players out")
    q.add_argument("--open-loop", action="store_true", help="piano without the learned correction")
    q.add_argument("--policy", default=POLICY)
    q.add_argument("--reuse", action="store_true", help="reuse the prepared piano part of an earlier run")
    q.add_argument("--no-video", action="store_true")
    q.add_argument("--out", help="output .mp4 (default work/<name>.mp4)")
    q.set_defaults(run=play)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
