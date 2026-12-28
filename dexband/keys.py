"""Piano geometry (RoboPianist constants), MIDI reading and automatic fingering."""

import itertools
import math

import numpy as np

from .robot import FINGERS

WW, WL, WH, GAP = 0.0225, 0.15, 0.0225, 0.001
BW, BL, BTOP = 0.010, 0.09, 0.0125  # black key: width, length, height above the white tops
CLEAR = 0.001  # side gap between a black key and the white cut-outs
WMAX, BMAX = math.atan(0.010 / WL), math.atan(0.008 / BL)
STIFF, SPRINGREF, DAMP, ARM = 2.0, -math.radians(1), 0.05, 0.001
HINGE_X = -WL / 2
SOUND = math.radians(0.5)  # a key sounds within this angle of its stop
TABLE = 0.75
KEY_BOTTOM = TABLE + 0.015  # keys must not reach the table
TOP = KEY_BOTTOM + WH  # top of the white keys
X_WHITE, X_BLACK, X_THUMB = 0.034, 0.003, 0.010
F = FINGERS
LEAD = 0.6  # every robot gets this long to move into place before the music starts, s

pitches = np.arange(21, 109)
is_black = np.array([p % 12 in (1, 3, 6, 8, 10) for p in pitches])
_w = np.cumsum(~is_black) - 1
width = 52 * WW + 51 * GAP
key_y = np.where(is_black, (_w + 1) * (WW + GAP) - GAP / 2, _w * (WW + GAP) + WW / 2) - width / 2


def key_max(k):
    return BMAX if is_black[k] else WMAX


def key_top(k):
    return TOP + (BTOP if is_black[k] else 0.0)


def contact(k, f):
    x = (X_BLACK if is_black[k] else X_WHITE) + (X_THUMB if f == 0 and not is_black[k] else 0.0)
    return np.array([x, key_y[k], key_top(k)])


def read_midi(path):
    """[(hand, key, on, off)], hand 0 = left, 1 = right. Two note tracks are the hands, else split at middle C."""
    import mido

    mf = mido.MidiFile(path)
    tempo = 500000
    tracks = []
    for tr in mf.tracks:
        for m in tr:
            if m.type == "set_tempo":
                tempo = m.tempo
    for tr in mf.tracks:
        t, live, notes = 0, {}, []
        for m in tr:
            t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
            if m.type == "note_on" and m.velocity:
                live[m.note] = t
            elif m.type in ("note_off", "note_on") and m.note in live:
                notes.append((m.note - 21, live.pop(m.note), t))
        if notes:
            tracks.append(notes)
    if len(tracks) == 2:
        tracks.sort(key=lambda n: np.mean([k for k, *_ in n]))
        return sorted(((h, *n) for h, ns in enumerate(tracks) for n in ns), key=lambda n: (n[2], n[1]))
    return sorted(((int(k >= 39), k, a, b) for ns in tracks for k, a, b in ns), key=lambda n: (n[2], n[1]))


SAME = 2.0


def fingering(notes, offsets, side, beam=300):
    """Beam search over finger assignments of one hand. offsets[f] = resting tip y relative to the wrist."""
    order = range(5) if side == 1 else range(4, -1, -1)  # low pitch -> which finger first
    events = []
    for i, (_, k, on, off) in enumerate(notes):
        if events and on - events[-1][0] < 0.03:
            events[-1][1].append(i)
        else:
            events.append((on, [i]))
    states = [(0.0, None, 0.0, {}, ())]  # cost, wrist y, time, finger -> (key, off), choices
    for on, idx in events:
        idx = sorted(idx, key=lambda i: notes[i][1])
        ys = np.array([key_y[notes[i][1]] for i in idx])
        nxt = []
        for cost, wy, wt, last, ch in states:
            for combo in itertools.combinations(order, len(idx)):
                o = offsets[list(combo)]
                held = [(f, k) for f, (k, off, _) in last.items() if off > on + 0.02 and f not in combo]
                ally = np.r_[ys, [key_y[k] for _, k in held]]
                allo = np.r_[o, [offsets[f] for f, _ in held]]
                w = np.mean(ally - allo)
                c = cost + np.sum(((ally - allo - w) / 0.018) ** 2)
                if wy is not None:
                    c += 0.35 * (abs(w - wy) / 0.02) + (abs(w - wy) / max(on - wt, 0.05) / 0.45) ** 2
                for i, f in zip(idx, combo):
                    k = notes[i][1]
                    if f in last:
                        pk, off, was = last[f]
                        if off > on + 0.02 and pk != k:
                            c += 40
                        elif pk != k and on - was < 0.4:
                            c += 6 * (1 - (on - was) / 0.4)  # time between strikes, not the silence
                        if pk != k:
                            c += (
                                SAME * (abs(key_y[k] - key_y[pk]) / max(on - was - 0.08, 0.04) / 0.5) ** 2
                            )  # one finger cannot be in two places
                    for g, (pk, off, was) in last.items():  # fingers must not cross each other
                        if g == f or g in combo or pk == k or (off < on and on - was > 0.35):
                            continue
                        if (k - pk) * (f - g) * (1 if side == 1 else -1) < 0:
                            c += 1.5 if 0 in (f, g) and off <= on + 0.02 else 20
                    if is_black[k] and f in (0, 4):
                        c += 0.6
                    c += (0, 0, 0, 0.1, 0.15)[f]
                nl = dict(last)
                nl.update({f: (notes[i][1], notes[i][3], on) for i, f in zip(idx, combo)})
                nxt.append((c, w, on, nl, ch + (tuple(zip(idx, combo)),)))
        nxt.sort(key=lambda s: s[0])
        states = nxt[:beam]
    best = states[0]
    return {i: f for pairs in best[4] for i, f in pairs}, best[0]
