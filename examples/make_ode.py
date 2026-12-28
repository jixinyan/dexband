"""Write examples/ode_to_joy.mid: Beethoven's theme (public domain) in a small arrangement for piano, guitar and drums."""

from pathlib import Path

import mido

TPB, BPM = 480, 112
D, E, FS, G, A = 74, 76, 78, 79, 81  # the tune, D major
LOW_A = 69
# (pitch, length in quarter notes); sixteen bars of 4/4
FIRST = [(FS, 1), (FS, 1), (G, 1), (A, 1), (A, 1), (G, 1), (FS, 1), (E, 1), (D, 1), (D, 1), (E, 1), (FS, 1)]
OPEN_END, CLOSED_END = [(FS, 1.5), (E, 0.5), (E, 2)], [(E, 1.5), (D, 0.5), (D, 2)]
MIDDLE = [
    *[(E, 1), (E, 1), (FS, 1), (D, 1)],
    *[(E, 1), (FS, 0.5), (G, 0.5), (FS, 1), (D, 1)],
    *[(E, 1), (FS, 0.5), (G, 0.5), (FS, 1), (E, 1)],
    *[(D, 1), (E, 1), (LOW_A, 2)],
]
TUNE = FIRST + OPEN_END + FIRST + CLOSED_END + MIDDLE + FIRST + CLOSED_END
CHORDS = "D A D A  D A D D  A D A D  D A D D".split()
BASS = {"D": (50, 57), "A": (45, 52)}  # left hand: root and fifth
GUITAR = {
    "D": (50, 57, 62, 66, 62, 57, 62, 57),
    "A": (45, 52, 57, 61, 57, 52, 57, 52),
}  # eighths over open chord shapes
KICK, SNARE, HAT, OPEN, CRASH, TOM1, TOM2 = 36, 38, 42, 46, 49, 48, 43


def tracks():
    piano, guitar, drums = [], [], []  # (start, length, pitch, velocity) in quarter notes
    t = 0.0
    for p, n in TUNE:
        piano.append((t, 0.9 * n, p, 92))
        t += n
    for bar, c in enumerate(CHORDS):
        b = 4 * bar
        for k, p in enumerate(BASS[c]):
            piano.append((b + 2 * k, 1.8, p, 72))
        if bar >= 4:
            guitar += [(b + k / 2, 0.9, p, 80) for k, p in enumerate(GUITAR[c])]
        if bar == 7:  # pick-up
            drums += [
                (b + 3, 0.1, SNARE, 90),
                (b + 3.25, 0.1, SNARE, 80),
                (b + 3.5, 0.1, TOM1, 95),
                (b + 3.75, 0.1, TOM2, 100),
            ]
        if bar >= 8:
            drums += [
                (b + k / 2, 0.1, HAT, 100 if k % 2 == 0 else 75)
                for k in range(8)
                if not (k == 0 and bar in (8, 12)) and not (k == 7 and bar % 4 == 3)
            ]
            drums += [
                (b, 0.1, KICK, 110),
                (b + 1, 0.1, SNARE, 105),
                (b + 2, 0.1, KICK, 95),
                (b + 2.5, 0.1, KICK, 90),
                (b + 3, 0.1, SNARE, 105),
            ]
            if bar in (8, 12):
                drums.append((b, 0.1, CRASH, 110))
            if bar == 11:
                drums.append((b + 3.5, 0.1, OPEN, 90))
    return (("piano", 0, 0, piano), ("guitar", 1, 25, guitar), ("drums", 9, 0, drums))


def main():
    f = mido.MidiFile(ticks_per_beat=TPB)
    for name, channel, program, notes in tracks():
        t = mido.MidiTrack([mido.MetaMessage("track_name", name=name)])
        if name == "piano":
            t.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM)))
        if channel != 9:
            t.append(mido.Message("program_change", channel=channel, program=program))
        ev = [(round(a * TPB), 1, p, v) for a, n, p, v in notes] + [
            (round((a + n) * TPB), 0, p, 0) for a, n, p, v in notes
        ]
        now = 0
        for at, on, p, v in sorted(ev):
            t.append(mido.Message("note_on" if on else "note_off", channel=channel, note=p, velocity=v, time=at - now))
            now = at
        f.tracks.append(t)
    f.save(str(Path(__file__).with_name("ode_to_joy.mid")))


if __name__ == "__main__":
    main()
