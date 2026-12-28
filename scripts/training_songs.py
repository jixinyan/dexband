"""Prepare ten-second excerpts of MAESTRO v3 for training: every piece at most once, a random place in each, a fixed seed.
python scripts/training_songs.py /path/to/maestro-v3.0.0 --split train --n 260"""

import argparse
import csv
import random
from pathlib import Path

from dexband.cli import prepare
from dexband.midi import parts
from dexband.piano.arrange import read_notes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("maestro", type=Path)
    p.add_argument("--split", default="train", choices=["train", "validation", "test"])
    p.add_argument("--n", type=int, default=260)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    with open(next(a.maestro.rglob("*.csv")), encoding="utf-8") as f:
        rows = sorted((r for r in csv.DictReader(f) if r["split"] == a.split), key=lambda r: r["midi_filename"])
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    seen, n = set(), 0
    for r in rows:
        if n == a.n:
            break
        if r["canonical_title"] in seen:  # the same piece played by two pianists counts once
            continue
        seen.add(r["canonical_title"])
        path = a.maestro / r["midi_filename"]
        start = rng.uniform(0, max(read_notes(path)[-1][1] - a.seconds, 0))
        notes = parts(path, start, a.seconds)["piano"]
        if len(notes) < 10:
            continue
        print(f"{a.split}_{n:03d}  {r['canonical_composer']}: {r['canonical_title']} at {start:.0f} s", flush=True)
        prepare(notes, f"{a.split}_{n:03d}", a.gpu)
        n += 1


if __name__ == "__main__":
    main()
