"""MIDI notes -> tablature: which string, fret and finger for every note, and where the hand sits. Beam search."""

import itertools

import numpy as np

from .model import NF, OPEN, fret_u, press_u

SIDE = 0.0154  # two fingertips side by side
cell = lambda f: float(fret_u(f) - fret_u(f - 1))


def where(notes):
    """Where along the neck each finger presses: {finger: u}. Fingers that share a fret stand side by side in it."""
    o = {}
    for f in {n[1] for n in notes if n[2] >= 0}:
        k = sorted({n[2] for n in notes if n[1] == f and n[2] >= 0})
        c = float(press_u(f)) if len(k) == 1 else float(fret_u(f - 1) + fret_u(f)) / 2
        for i, x in enumerate(k):
            o[x] = c + SIDE * (i - (len(k) - 1) / 2)
    return o


def group(notes, eps=0.055):
    G = []
    for n in sorted(notes, key=lambda n: (n[1], n[0])):
        if G and n[1] - G[-1][0][1] <= eps:
            G[-1].append(n)
        else:
            G.append([n])
    return G


def fit_range(notes):
    """Move single notes by octaves only when the guitar has no such pitch. Returns notes and how many moved."""
    out, k = [], 0
    for p, a, b, v in notes:
        q = p
        while q < OPEN[0]:
            q += 12
        while q > OPEN[-1] + NF:
            q -= 12
        k += q != p
        out.append((q, a, b, v))
    return out, k


def shapes(ps):
    """All ways to hold these pitches at once: list of (strings, frets, fingers, position, static cost)."""
    out = []
    opts = [[(s, p - OPEN[s]) for s in range(6) if 0 <= p - OPEN[s] <= NF] for p in ps]
    for c in itertools.product(*opts):
        S = [s for s, _ in c]
        Fr = [f for _, f in c]
        if len(set(S)) < len(S):
            continue
        gaps = sum(1 for s in range(min(S), max(S) + 1) if s not in S)
        fr = [(f, s, i) for i, (s, f) in enumerate(c) if f > 0]
        base = 2.5 * gaps + 0.02 * sum(Fr) + 0.05 * sum(abs(s - 3) for s in S)
        if not fr:
            out.append((S, Fr, [-1] * len(c), None, base))
            continue
        lo, hi = min(fr)[0], max(fr)[0]
        if fret_u(hi) - fret_u(lo) > 0.115 or len(fr) > 6:
            continue
        fr.sort(key=lambda x: (x[0], x[1]))  # lower fret first; on one fret the lower string gets the lower finger
        parts = [[]]  # one finger may hold two neighbouring strings on one fret
        for x in fr:
            parts = [q + [[x]] for q in parts] + [
                q[:-1] + [q[-1] + [x]]
                for q in parts
                if q and len(q[-1]) == 1 and q[-1][0][0] == x[0] and q[-1][0][1] + 1 == x[1]
            ]
        for gr in parts:
            if len(gr) > 4:
                continue
            nf = {f: sum(q[0][0] == f for q in gr) for f in {q[0][0] for q in gr}}
            if any(n > 1 and cell(f) < SIDE * (n - 1) + 0.0045 for f, n in nf.items()):
                continue
            b2 = base + sum(0.9 * (n - 1) for n in nf.values()) + 0.35 * sum(len(q) > 1 for q in gr)
            for fi in itertools.combinations(range(4), len(gr)):
                for p in range(max(1, lo - 3), lo + 2):
                    st = [q[0][0] - p - i for q, i in zip(gr, fi)]
                    if max(map(abs, st)) > 1 or p > NF - 1:
                        continue
                    fg = [-1] * len(c)
                    for q, k in zip(gr, fi):
                        for f, s, i in q:
                            fg[i] = k
                    out.append(
                        (
                            S,
                            Fr,
                            fg,
                            p,
                            b2 + 0.25 * (p == 1) + 0.5 * sum(map(abs, st)) + 0.1 * (len(fr) == 1 and fi[0] == 3),
                        )
                    )
    return out


def solve(notes, beam=400):
    """notes: (pitch, on, off, loudness). Returns events [dict(t, notes=[(string, fret, finger, note index)], p)], dropped note indices."""
    ix = {id(n): i for i, n in enumerate(notes)}
    G = group(notes)
    B = [(0.0, None, {}, {}, None, ())]
    drop = []  # cost, position, finger -> (s, f, t), string -> (t, off, finger), last strings, history
    cache = {}
    for g in G:
        t = g[0][1]
        g = sorted(g, key=lambda n: n[0])
        seen = set()
        keep = []
        for n in g[::-1]:  # duplicates and more than four fretted notes cannot be played: keep the outer ones
            if n[0] in seen:
                drop.append(ix[id(n)])
            else:
                seen.add(n[0])
                keep.append(n)
        g = keep[::-1]
        while True:
            k = tuple(n[0] for n in g)
            H = cache.setdefault(k, shapes(k))
            if H or len(g) == 1:
                break
            m = len(g) // 2
            drop.append(ix[id(g[m])])
            g = g[:m] + g[m + 1 :]
        if not H:
            raise ValueError(f"cannot play {k}")
        N = []
        for c, p0, fg, st, last, hist in B:
            for S, Fr, fi, p, c0 in H:
                q = p0 if p is None else p
                cc = c + c0
                w = 0.0
                if p is not None and p0 is not None and p != p0:
                    d = abs(float(fret_u(p) - fret_u(p0)))
                    w += 0.6 + 10 * d + 2.5 * d / max(t - hist[-1][0] - 0.08, 0.03)
                for s, f, k in zip(S, Fr, fi):
                    if k >= 0 and k in fg and (fg[k][0], fg[k][1]) != (s, f):
                        dt = t - fg[k][2]
                        d = np.hypot(
                            float(press_u(f) - press_u(fg[k][1])) - (float(fret_u(p) - fret_u(p0)) if p0 else 0),
                            0.009 * (s - fg[k][0]),
                        )
                        w += 0.15 + 0.5 * max(0, 0.25 - dt) / 0.1 + d / max(dt - 0.1, 0.02) * 0.5
                        o = fg[k][3]
                        w += 0.6 * np.clip((o - t) / 0.3, 0, 1)  # a note that should still ring is cut off
                for k2, (s2, f2, t2, o2) in fg.items():  # a ringing note is cut when another finger needs its place
                    if o2 > t + 0.03 and any(
                        k >= 0 and k != k2 and (float(press_u(f) - press_u(f2))) * (k - k2) < 0.0155
                        for f, k in zip(Fr, fi)
                    ):
                        w += 0.7 * np.clip((o2 - t) / 0.3, 0, 1) + (0.6 if t - t2 < 0.2 else 0.15)
                for s, (t0, off, k) in st.items():
                    if s in S and off > t + 0.05:
                        w += 0.5 * np.clip((off - t) / 0.3, 0, 1)
                if last is not None:
                    a, b = min(S), max(S)
                    g0, g1 = last
                    w += 0.08 * max(0, min(abs(a - g0), abs(b + 1 - g0), abs(a - g1), abs(b + 1 - g1)))
                nf = dict(fg)
                ns = dict(st)
                for s, f, k, n in zip(S, Fr, fi, g):
                    if k >= 0:
                        nf[k] = (s, f, t, n[2])
                    ns[s] = (t, n[2], k)
                N.append(
                    (
                        cc + w,
                        q,
                        nf,
                        ns,
                        (min(S), max(S) + 1),
                        hist + ((t, tuple(zip(S, Fr, fi, (ix[id(n)] for n in g))), q),),
                    )
                )
        N.sort(key=lambda x: x[0])
        B, seen = [], set()
        for x in N:
            k = (x[1], tuple(sorted((a, b[0], b[1]) for a, b in x[2].items() if t - b[2] < 0.6)), x[5][-1][1])
            if k in seen:
                continue
            seen.add(k)
            B.append(x)
            if len(B) == beam:
                break
    ev = [dict(t=t, notes=list(n), p=p) for t, n, p in B[0][5]]
    P = [e["p"] for e in ev]
    first = next((p for p in P if p is not None), 1)
    for i, e in enumerate(ev):
        e["p"] = e["p"] if e["p"] is not None else (ev[i - 1]["p"] if i else first)
    return ev, sorted(drop), B[0][0]


def text(ev):
    return " ".join(
        "+".join(f"{'EADGBe'[s]}{f}{'' if k < 0 else 'imrp'[k]}" for s, f, k, _ in e["notes"]) + f"@{e['p']}"
        for e in ev
    )
