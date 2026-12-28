# What DexBand builds on

Nothing below is copied into this repository unless the table says so. `scripts/setup.sh` downloads the first three.

| Project | Used for | License |
|---|---|---|
| [LeanRetarget](https://github.com/lean-retarget/lean-retarget) 1.0.0, commit `20283a31` | hand motion and commands for the piano; `patches/lean-retarget-fixed-object.patch` changes seven lines of it | MIT, copyright 2026 The LeanRetarget Authors. Later versions have another license. |
| [DexRetargetBench / h2r-bench](https://github.com/DexRetargetBench/h2r-bench) | task format | Apache-2.0 |
| [mjlab](https://github.com/mujocolab/mjlab) | Unitree G1 model | Apache-2.0; the G1 model comes from Unitree Robotics (BSD-3-Clause) |
| [Sharpa Wave](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) | hand model, as shipped with LeanRetarget's examples | Apache-2.0 |
| [OakInk2](https://oakink.net/v2) | LeanRetarget's example task is read at run time as a file-format template and for a stand-in hand surface | CC BY-SA 4.0 for the example |
| [RoboPianist](https://github.com/google-research/robopianist) | key sizes, spring and damping values in `dexband/keys.py` | Apache-2.0, copyright 2023 The RoboPianist Authors |
| [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | simulation | Apache-2.0 |
| [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (Hawthorne et al., 2019) | music the piano policy was trained on | CC BY-NC-SA 4.0 |

The example `examples/ode_to_joy.mid` is Beethoven's theme, which is in the public domain, in an arrangement written for this
repository (`examples/make_ode.py`).
