"""Which notes the simulated piano sounded, and how many of them were wanted."""

import numpy as np

from ..keys import SOUND, key_max


def heard(log, hz=300):
    """Notes that actually sound: a key within 0.5 degrees of its stop; released below 60% of travel."""
    kmax = np.array([key_max(k) for k in range(88)])
    out = []
    for k in range(88):
        on = None
        for i, a in enumerate(log[:, k]):
            if on is None and a >= kmax[k] - SOUND:
                on = i
            elif on is not None and a < 0.6 * kmax[k]:
                out.append((k, on / hz, i / hz))
                on = None
        if on is not None:
            out.append((k, on / hz, len(log) / hz))
    return sorted(out, key=lambda n: n[1])


def match(want, notes, tol):
    """want: [(key, onset)], notes: [(key, on, off)]. One to one, right key, onset within tol -> (hits, wanted, played)."""
    used, h = set(), 0
    for k, on in sorted(want, key=lambda n: n[1]):
        c = [(abs(b - on), j) for j, (q, b, _) in enumerate(notes) if q == k and j not in used and abs(b - on) <= tol]
        if c:
            used.add(min(c)[1])
            h += 1
    return h, len(want), len(notes)


def f1(hits, wanted, played):
    return 2 * hits / max(wanted + played, 1)
