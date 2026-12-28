"""Measure dexband/data/drum_timing.json: the shortest time in which each hand really gets from one pad to another. Each pair is
alternated twelve times in simulation at eight speeds; the planner then never asks a hand for more. Run it after changing the kit
(and `dexband setup`)."""

import json
import os
from multiprocessing import Pool

import numpy as np

from dexband.drums.play import TIMING, Drummer, score
from dexband.drums.pose import PADS

GAPS = (0.10, 0.13, 0.16, 0.19, 0.22, 0.26, 0.30, 0.36)


def alternate(job):
    side, a, b, gap = job
    D = Drummer(dict(TABLE=0))
    want = [(i * gap + D.c["LEAD"], (a, b)[i % 2], 85) for i in range(12)]
    plan = dict(left=[], right=[], kick=[], hat=D.pedal(want), drop=[])
    plan[side] = want
    r = D.simulate(D.reference(plan, np.ceil((11 * gap + D.c["LEAD"] + 0.5) * 30) / 30))
    return score(want, r["hits"], 0.05)["F1"]


def main():
    ok = Drummer().P["ok"]
    pairs = [(s, a, b) for s in ("left", "right") for a in PADS for b in PADS if a < b and ok[s, a] and ok[s, b]]
    pairs = [p for p in pairs if p[1:] != ("hhc", "hho")]  # one cymbal: the pedal makes the difference
    jobs = [(*p, g) for p in pairs for g in GAPS]
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as pool:
        f1 = np.reshape(pool.map(alternate, jobs, chunksize=1), (len(pairs), len(GAPS)))
    out = {}
    for (s, a, b), f in zip(pairs, f1):
        good = [g for i, g in enumerate(GAPS) if (f[i:] > 0.89).all()]
        out[f"{s}|{a}|{b}"] = out[f"{s}|{b}|{a}"] = min(good, default=0.45)
        print(f"{s:5s} {a:5s} <-> {b:5s} {out[f'{s}|{a}|{b}']:.2f} s   F1 % " + " ".join(f"{100 * x:3.0f}" for x in f))
    TIMING.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
