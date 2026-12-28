"""MIDI -> fingering -> 30 Hz wrist and fingertip targets in piano coordinates."""

import numpy as np
from scipy.linalg import solveh_banded

from ..keys import HINGE_X, LEAD, TOP, X_WHITE, F, contact, fingering, key_max, read_midi

DOWN, UP, OVER, HOVER, IDLE = 0.09, 0.075, 0.0015, 0.011, 0.015
JUMP = 0.6  # m/s, average wrist speed allowed in a jump


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def make_plan(midi, rest, fps=30.0, max_s=None):
    raw = [n for n in read_midi(midi) if max_s is None or n[2] < max_s]
    notes = [[h, k, on + LEAD, off + LEAD] for h, k, on, off in raw]
    T = int(np.ceil((max(n[3] for n in notes) + 0.5) * fps)) + 1
    t = np.arange(T) / fps
    plan = {"t": t, "notes": notes, "finger": [None] * len(notes), "hands": {}, "fps": fps}
    theta = np.zeros((T, 88))
    for h, side in enumerate(("left", "right")):
        ids = [i for i, n in enumerate(notes) if n[0] == h]
        tips0 = np.array(rest[side]["tips"])
        W0 = np.array(rest[side]["wrist_pos"])
        off_f = tips0 - W0
        fi, cost = fingering([notes[i] for i in ids], off_f[:, 1], h) if ids else ({}, 0.0)
        per = [[] for _ in F]
        for j, i in enumerate(ids):
            plan["finger"][i] = fi[j]
            per[fi[j]].append(list(notes[i]) + [i])
        # leave room to lift before the same key or the same finger plays again
        nxt = {}
        for i in sorted(ids, key=lambda i: -notes[i][2]):
            k = notes[i][1]
            if k in nxt:
                notes[i][3] = max(min(notes[i][3], nxt[k] - 0.10), notes[i][2] + 0.04)
            nxt[k] = notes[i][2]
        for f in range(5):
            for a, b in zip(per[f], per[f][1:]):
                notes[a[4]][3] = max(min(notes[a[4]][3], b[2] - (0.10 if a[1] == b[1] else 0.13)), a[2] + 0.05)
        # a jump needs travel time: let go earlier the farther the wrist has to move for the next notes
        ev = []
        for i in sorted(ids, key=lambda i: notes[i][2]):
            if ev and notes[i][2] - ev[-1][0] < 0.03:
                ev[-1][1].append(i)
            else:
                ev.append((notes[i][2], [i]))
        goal = [
            np.mean([contact(notes[i][1], plan["finger"][i]) - off_f[plan["finger"][i]] for i in e], 0) for _, e in ev
        ]
        for a in range(len(ev)):
            for b in range(a + 1, min(a + 9, len(ev))):
                D = np.linalg.norm((goal[b] - goal[a])[:2])
                on2 = ev[b][0]
                if D < 0.045:
                    continue
                for i in ev[a][1]:
                    notes[i][3] = min(
                        notes[i][3], max(on2 - 0.10 - D / JUMP, notes[i][2] + min(0.12, 0.5 * (on2 - notes[i][2])))
                    )
                break
        # and lift the whole hand in an arc over the keys while nothing is held, as pianists do
        arc = np.zeros(T)
        for a in range(len(ev) - 1):
            D = np.linalg.norm((goal[a + 1] - goal[a])[:2])
            on2 = ev[a + 1][0]
            t0 = max(notes[i][3] for i in ids if notes[i][2] < on2 - 0.01) + 0.02
            t1 = on2 - 0.04
            dt = t1 - t0
            if D >= 0.045 and dt > 0.08:
                arc = np.maximum(
                    arc,
                    np.clip(0.15 * D, 0.008, 0.028)
                    * smooth((t - t0) / (0.4 * dt))
                    * (1 - smooth((t - t1 + 0.4 * dt) / (0.4 * dt))),
                )
        # wrist: least squares over all presses with an acceleration penalty
        A = np.zeros((T, 3))
        B = np.zeros((T, 3))
        wz = np.array([1, 1, 0.3])
        for i in ids:
            _, k, on, of = notes[i]
            f = plan["finger"][i]
            w = ((t >= on - 0.06) & (t <= max(of, on + 0.05))).astype(float)
            A += w[:, None] * wz
            B += w[:, None] * wz * (contact(k, f) - off_f[f])
        home = np.array([X_WHITE, (-0.25 if h == 0 else 0.15), TOP]) + W0
        # banded form of  diag(a) + lambda * D2' D2
        lam = 0.09**4 * fps**4
        pen = np.zeros((3, T))
        for r, v in ((0, (1.0, -2.0, 1.0)),):
            for i in range(3):
                for j in range(i, 3):
                    pen[j - i, i : T - 2 + i] += lam * v[i] * v[j]
        W = np.empty((T, 3))
        for a in range(3):
            H = pen.copy()
            H[0] += A[:, a] + (1e-3 if ids else 1.0)
            ref = (
                np.interp(t, t[A[:, a] > 0], (B[:, a] / np.maximum(A[:, a], 1e-9))[A[:, a] > 0])
                if ids
                else np.full(T, home[a])
            )
            W[:, a] = solveh_banded(H, B[:, a] + (1e-3 if ids else 1.0) * ref, lower=True)
        tips = np.empty((T, 5, 3))
        press = np.full((T, 5), -1)
        for f in range(5):
            idle = W + off_f[f] + [0, 0, IDLE]
            seq = sorted((notes[p[4]][2], notes[p[4]][3], p[1]) for p in per[f])
            xy = idle[:, :2].copy()
            z = idle[:, 2].copy()
            for j, (on, of, k) in enumerate(seq):
                c = contact(k, f)
                lever = c[0] - HINGE_X
                next_on = seq[j + 1][0] if j + 1 < len(seq) else 1e9
                down = min(DOWN, max(on - (seq[j - 1][1] if j else -9), 0.05) * 0.6)
                deep = lever * np.tan(key_max(k)) + OVER
                # descent ends just after the onset, so the key passes its sounding point on time
                s_down = smooth((t - (on + 0.012 - down)) / down)
                s_up = smooth((t - of) / UP)
                here = (t > (seq[j - 1][1] if j else -9)) & (t <= (of + UP if j + 1 < len(seq) else 1e9))
                come = smooth((t - (on - down - 0.13)) / 0.13) if on - (seq[j - 1][1] if j else -9) > 0.35 else None
                if come is None:  # short gap: slide straight from the previous key
                    pc = contact(seq[j - 1][2], f)
                    a0 = seq[j - 1][1] + 0.02
                    a1 = on - (1.0 if on - seq[j - 1][1] > 0.2 else 0.6) * down  # be above the key before going down
                    u = smooth((t - a0) / max(a1 - a0, 1e-3))
                    base = pc + u[:, None] * (c - pc)
                else:
                    base = idle + come[:, None] * (c - idle)
                m = here & (t <= of + UP * 0.4)
                hover = (
                    np.maximum(
                        base[:, 2],
                        c[2] * (come if come is not None else 1) + base[:, 2] * (0 if come is None else 1 - come),
                    )
                    + HOVER
                )
                xy[m] = base[m, :2]
                z[m] = (hover - s_down * (HOVER + deep))[m]
                r = t > of  # release, then drift back to the resting hover
                if r.any():
                    go = smooth((t - of - 0.4 * UP) / 0.16)
                    end = t < (next_on - 0.0)
                    rr = r & end
                    xy[rr] = (c[:2] + go[:, None] * (idle[:, :2] - c[:2]))[rr]
                    z[rr] = ((c[2] - deep + s_up * (HOVER + deep)) * (1 - go) + idle[:, 2] * go)[rr]
                inside = (t > on - down) & (t < of + UP)
                d = np.clip(c[2] - z, 0, None) * inside
                theta[:, k] = np.maximum(theta[:, k], np.arctan(d / lever))
                press[inside & (d > 0), f] = k
            tips[:, f, :2] = xy
            tips[:, f, 2] = z + arc
        plan["hands"][side] = {"wrist": W + arc[:, None] * [0, 0, 1], "tips": tips, "press": press, "cost": cost}
    plan["theta"] = theta
    return plan
