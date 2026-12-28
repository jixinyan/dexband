"""Any piano MIDI -> two-hand score a pair of five-finger hands can attempt.
Tempo map and piano-track selection, beam search for the hand of every note, then a rule that drops what no hand can hold."""

import json
from pathlib import Path

import mido
import numpy as np

from ..keys import key_y

SPAN, CHORD = 0.19, 0.035  # widest reach of one hand (a ninth), onsets this close are one chord


def read_notes(path, programs=range(0, 8), strict=False):
    """[(key 0-87, on, off)] in seconds: full tempo map, no drums, only the given programs when the file has some.
    strict: nothing at all when the file has none of them."""
    mf = mido.MidiFile(path)
    t = 0.0
    prog, live, out = {}, {}, []
    for m in mf:  # iterating a MidiFile merges tracks and applies every tempo change
        t += m.time
        if m.type == "program_change":
            prog[m.channel] = m.program
        elif m.type == "note_on" and m.velocity:
            c = (m.channel, m.note)
            if c in live:
                a, p = live.pop(c)
                out.append((m.note - 21, a, t, m.channel, p))
            live[c] = (t, prog.get(m.channel, 0))
        elif m.type in ("note_on", "note_off") and (m.channel, m.note) in live:
            a, p = live.pop((m.channel, m.note))
            out.append((m.note - 21, a, t, m.channel, p))
    out = [n for n in out if n[3] != 9 and 0 <= n[0] < 88 and n[2] > n[1]]
    if strict or any(n[4] in programs for n in out):
        out = [n for n in out if n[4] in programs]
    best = {}
    for k, a, b, *_ in sorted(out, key=lambda n: n[1]):  # one key can only be struck once at a time
        if k in best and a - best[k][-1][0] < 0.03:
            best[k][-1] = (best[k][-1][0], max(b, best[k][-1][1]))
        else:
            best.setdefault(k, []).append((a, b))
    for v in best.values():  # struck again while still down: the earlier note ends there
        for i in range(len(v) - 1):
            v[i] = (v[i][0], min(v[i][1], v[i + 1][0] - 0.02))
    return sorted(((k, a, b) for k, v in best.items() for a, b in v), key=lambda n: (n[1], n[0]))


def split_hands(notes, beam=150):
    """Hand of every note (0 left, 1 right). Within a chord the hands never cross; moving, stretching and holding cost."""
    ev = []
    for i, (k, a, b) in enumerate(notes):
        if ev and a - ev[-1][0] < CHORD:
            ev[-1][1].append(i)
        else:
            ev.append((a, [i]))
    st = [
        (0.0, (key_y[27], key_y[51]), (-9.0, -9.0), ((), ()), ())
    ]  # cost, hand centres, last use, held notes, choices
    for a, ids in ev:
        ids = sorted(ids, key=lambda i: notes[i][0])
        ys = np.array([key_y[notes[i][0]] for i in ids])
        nx = []
        for c0, cen, use, held, ch in st:
            for cut in range(len(ids) + 1):
                c, cn, un, hn = c0, list(cen), list(use), [None, None]
                for h, part in ((0, slice(0, cut)), (1, slice(cut, None))):
                    y = ys[part]
                    H = [(yy, off) for yy, off in held[h] if off > a + 0.03]
                    if len(y):
                        m = (y[0] + y[-1]) / 2
                        d = abs(m - cen[h])
                        w = y[-1] - y[0]
                        allw = max([y[-1]] + [q for q, _ in H]) - min([y[0]] + [q for q, _ in H])
                        c += (
                            60 * max(len(y) - 5, 0)
                            + 60 * max(w - SPAN, 0) / 0.02
                            + 6 * max(w - 0.14, 0) / 0.05
                            + 8 * max(d - 0.04, 0)
                            + 0.6 * (d / max(a - use[h], 0.06)) ** 2
                        )
                        c += (
                            2.0 * (allw > SPAN)
                            + 0.5 * max(len(y) + len(H) - 5, 0)
                            + (
                                1.2 * np.maximum(y - key_y[43], 0).sum()
                                if h == 0
                                else 1.2 * np.maximum(key_y[35] - y, 0).sum()
                            )
                            / 0.1
                        )
                        cn[h], un[h] = m, a
                    hn[h] = tuple(H) + tuple((key_y[notes[i][0]], notes[i][2]) for i in ids[part])
                c += 4 * max(cn[0] - cn[1] + 0.05, 0) / 0.05
                nx.append((c, tuple(cn), tuple(un), tuple(hn), ch + (cut,)))
        nx.sort(key=lambda s: s[0])
        st = nx[:beam]
    hand = [0] * len(notes)
    for (a, ids), cut in zip(ev, st[0][4]):
        for j, i in enumerate(sorted(ids, key=lambda i: notes[i][0])):
            hand[i] = int(j >= cut)
    return hand, ev


def arrange(notes):
    """-> kept [(hand, key, on, off)], dropped [(hand, key, on, why)]. Melody top and bass bottom are kept first."""
    hand, ev = split_hands(notes)
    keep, drop = [], []
    for a, ids in ev:
        for h in (0, 1):
            g = sorted((i for i in ids if hand[i] == h), key=lambda i: notes[i][0])
            while g and key_y[notes[g[-1]][0]] - key_y[notes[g[0]][0]] > SPAN:
                x = g[-1] if h == 0 else g[0]
                g.remove(x)
                drop.append((h, notes[x][0], notes[x][1], "span"))
            while len(g) > 5:
                x = g[len(g) // 2]
                g.remove(x)
                drop.append((h, notes[x][0], notes[x][1], "fingers"))
            keep += [(h, *notes[i]) for i in g]
    return sorted(keep, key=lambda n: (n[2], n[1])), drop


def write(kept, path):
    mf = mido.MidiFile(ticks_per_beat=1000)  # 120 bpm, so 1 tick = 0.5 ms
    for h, name in ((1, "right"), (0, "left")):
        tr = mido.MidiTrack()
        mf.tracks.append(tr)
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        ev = []
        if h == 1:
            tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        for hh, k, a, b in kept:
            if hh == h:
                s, e = round(a * 2000), round(b * 2000)
                ev += [(s, 1, k + 21), (max(e - 1, s + 1), 0, k + 21)]
        now = 0
        for t, on, p in sorted(ev):
            tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=80 if on else 0, time=t - now))
            now = t
    mf.save(path)


def excerpt(notes, start, dur):
    return [(k, a - start, min(b, start + dur + 0.3) - start) for k, a, b in notes if start <= a < start + dur]


def prepare(notes, out):
    """Arrange a piano part and write it to out/score.mid and out/score.json. Returns kept and dropped notes."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kept, drop = arrange(notes)
    write(kept, out / "score.mid")
    json.dump({"full": notes, "kept": kept, "drop": drop}, open(out / "score.json", "w"))
    return kept, drop
