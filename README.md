# DexBand

Three humanoid robots with five-fingered hands play **piano, guitar and drums** together from an ordinary MIDI file, in one
MuJoCo simulation. Every sound comes from a contact: a key pushed to its stop, a string pressed on a fret and crossed by the
pick, a stick on a drum. Nothing is trained per song.

![DexBand playing the example in this repository](docs/dexband.jpg)

Each robot is a Unitree G1 with two Sharpa Wave hands (22 joints each). The band is a single model with 497 bodies and 334
degrees of freedom, stepped at 1800 Hz, with the G1's real motor limits on every arm and leg.

## How it works

| | from notes to motion | from motion to torque |
|---|---|---|
| **Piano** | split between the hands, fingering by beam search, planned wrist and fingertip paths, then [LeanRetarget](https://github.com/lean-retarget/lean-retarget) turns them into robot hand motion and commands | arm inverse kinematics, inverse dynamics + PD, plus a **residual RL policy** (one for all songs) that corrects finger and arm targets 30 times a second |
| **Guitar** | tablature by beam search (string, fret, finger, hand position), fingertip and pick paths | whole-arm inverse kinematics, inverse dynamics + PD |
| **Drums** | which limb plays what by beam search, strike postures found once per kit, stick and pedal splines | inverse dynamics + PD, steering back to the plan before every stroke |

Only the piano uses LeanRetarget and reinforcement learning. The guitar and the drums are planning and model-based control: they
were accurate enough without a policy.

The three controllers are written for one robot each. On stage each runs in its own thread, and a shared world steps all of
them together ([`band.py`](dexband/band.py)); a check at start-up confirms that joining the scenes changed no physical parameter.

## Results

Note F1: right note, onset within 50 ms, each played note counted once; notes no hand can reach count as missed.

| | unseen music | F1 |
|---|---|---|
| Piano, open loop | 20 ten-second excerpts, sealed until the end | 0.783 |
| Piano, with the residual policy | the same 20 | **0.912** (all 20 improve, worst 0.689) |
| Guitar | 36 excerpts | 0.824 (single notes 0.94, chords 0.84, two notes at once 0.70) |
| Drums | 30 grooves | 0.974 (median 0.993, worst 0.799) |

What these numbers do not say:

- The same 30 grooves were scored once before, on an earlier and smaller kit (0.98). The number above is for the standard-size
  kit in this repository.
- LeanRetarget's result depends slightly on the GPU. The piano scores above were prepared on an RTX PRO 6000. Eight
  development excerpts prepared there score 0.950 with the policy, prepared on an RTX 5080 they score 0.935.
- Everything is simulation. No part of it has run on a real robot.
- The players are seated, with the pelvis fixed to the stool.
- The drumsticks are fixed in closed hands and the pick to the index finger. In a version where the fingers really hold the
  sticks by friction, the drums score 0.90.
- LeanRetarget was not compared with plain inverse kinematics here, so the piano result is no evidence for either.
- The sound is synthesised from the contact events. It is not a recording of anything.

## Install

Linux, an NVIDIA GPU (LeanRetarget and training use it) and [uv](https://docs.astral.sh/uv/). About 10 GB, most of it PyTorch.

```bash
git clone https://github.com/jixinyan/dexband.git
cd dexband
bash scripts/setup.sh     # LeanRetarget, h2r-bench and the G1 model, at pinned versions
uv sync
uv run dexband setup      # builds the scenes, about 15 s
uv run pytest             # optional
```

## Play

```bash
# the example: Beethoven's Ode to Joy for piano, guitar and drums
uv run dexband play examples/ode_to_joy.mid

# nine seconds of your own file, piano only
uv run dexband play song.mid --only piano --start 30 --seconds 9
```

The example comes out like this: piano 94 of 94 notes (93 without the policy), guitar 79 of 96, drums 105 of 107. The guitar and
the drums each play one extra note.
Twelve of the 17 missing guitar notes are the same one, the A that the index finger holds on the G string.

The video, the sound and the recorded joint positions land in `work/`. General MIDI programs decide who plays what: 1-8 go to
the pianist, 25-32 to the guitarist, channel 10 to the drummer. A file without a guitar goes to the pianist as a whole.

Preparing a piano part takes two to three seconds per second of music on an RTX 5080, most of it LeanRetarget's inverse
kinematics, and up to five in very dense passages; `--reuse` keeps it.
`--open-loop` switches the policy off.

## Train the piano policy

```bash
uv run python scripts/training_songs.py /path/to/maestro-v3.0.0 --split train --n 260
uv run python scripts/training_songs.py /path/to/maestro-v3.0.0 --split validation --n 12
uv run python -m dexband.piano.train work/policy --train work/songs/train_* --dev work/songs/validation_*
```

PPO in MuJoCo Warp, 4096 worlds. The policy starts at exactly zero, so training starts from the open-loop pianist. It is scored
in plain MuJoCo at 600 Hz, not in the simulator it was trained in.

## Layout

```
dexband/
  midi.py keys.py robot.py     which notes for whom, the keyboard, the shared robot
  piano/    arrange -> plan -> task + lean -> seated -> reference -> play      env, ppo, train: the residual policy
  guitar/   tab -> play        model: the guitar, ik: whole-arm inverse kinematics
  drums/    pose -> play       scene: the kit, its pedals and the drummer
  band.py                      one world for all three
  audio.py render.py cli.py
```

## License

The code is under [Apache-2.0](LICENSE). The policy weights (`dexband/data/piano_residual.pt`) were trained on excerpts of the MAESTRO dataset and are released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), like the dataset.
[THIRD_PARTY.md](THIRD_PARTY.md) lists what DexBand builds on. `scripts/setup.sh` pins LeanRetarget 1.0.0, which its authors
released under the MIT license; they changed the license afterwards, so read it before you move to a later version.
