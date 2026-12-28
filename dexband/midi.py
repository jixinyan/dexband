"""Read a multi-track MIDI file: which notes belong to which player."""

import mido

from .drums.play import read_midi as read_drums
from .piano.arrange import read_notes

PIANO, GUITAR = range(0, 8), range(24, 32)  # General MIDI programs


def parts(path, start=0.0, seconds=1e9):
    """{"piano": [(key 0-87, on, off)], "guitar": [(midi pitch, on, off, loudness)], "drums": [(time, pad, velocity)]}.
    Drums are channel 10. A file without a guitar goes to the pianist as a whole, whatever its programs are."""
    end = start + seconds
    guitar = read_notes(path, GUITAR, strict=True)
    piano = read_notes(path, PIANO, strict=bool(guitar))
    cut = lambda notes: [(k, a - start, min(b, end) - start) for k, a, b in notes if start <= a < end]
    drums, _ = read_drums(str(path), start, end)
    return dict(piano=cut(piano), guitar=[(k + 21, a, b, 0.7) for k, a, b in cut(guitar)], drums=drums)


def single_note(path, note=60):
    """The smallest piece of music, used to build the scenes that do not depend on the song."""
    f = mido.MidiFile(ticks_per_beat=480)
    for n in (note, note - 12):
        t = mido.MidiTrack([mido.Message("note_on", note=n, velocity=80), mido.Message("note_off", note=n, time=480)])
        f.tracks.append(t)
    f.save(str(path))
