"""Synthesised sound of what the robots really played (no samples), and the mix."""

import wave

import numpy as np
from scipy.signal import fftconvolve, lfilter

SR = 44100


def _string(f, dur, loud, sr, rng):
    n = int((dur + 0.12) * sr)
    P = sr / f
    L = int(P - 0.5)
    frac = P - 0.5 - L
    ex = rng.uniform(-1, 1, L + 1)
    ex = lfilter([1 - (0.75 - 0.5 * loud)], [1, -(0.75 - 0.5 * loud)], ex)
    ex -= ex.mean()
    ex /= np.abs(ex).max() + 1e-9
    k = max(int(0.13 * L), 1)
    x = np.zeros(n)
    x[: len(ex)] += ex
    x[k : k + len(ex)] -= 0.8 * ex[: max(min(len(ex), n - k), 0)]  # picked at 13 % of the string
    rho = 0.5 ** (1 / (f * np.interp(f, [80, 700], [2.2, 0.8])))
    b, c = 1 - frac, frac  # half-life 2.2 s on low notes, 0.8 s on high ones
    a = np.zeros(L + 3)
    a[0] = 1
    h = rho * np.convolve([0.5, 0.5], [b, c])
    a[L : L + 3] -= h
    y = lfilter([1.0], a, x)
    rel = int(dur * sr)
    g = np.ones(n)
    m = n - rel
    g[rel:] = np.exp(-np.arange(m) / (0.025 * sr))
    return y * g * loud


def guitar(events, seconds, sr=44100, seed=0):
    """events: (midi pitch, onset s, off s, loudness 0-1)."""
    out = np.zeros(int(seconds * sr) + 1)
    rng = np.random.default_rng(seed)
    for p, a, b, v, *_ in events:
        i = int(a * sr)
        if i >= len(out) or b <= a:
            continue
        y = _string(440 * 2 ** ((p - 69) / 12), min(b - a, 6.0), float(np.clip(v, 0.05, 1)), sr, rng)[: len(out) - i]
        out[i : i + len(y)] += y
    w = out.copy()
    for f0, q, g in ((105, 6, 0.5), (205, 8, 0.35), (400, 6, 0.15)):  # body: three resonances
        r = np.exp(-np.pi * f0 / q / sr)
        th = 2 * np.pi * f0 / sr
        y = lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], out)
        w += g * y / (np.abs(y).max() + 1e-9) * np.abs(out).max()
    w /= max(np.abs(w).max(), 1e-9) / 0.8
    return w[: int(seconds * sr)]


def _env(t, a, d):
    return np.minimum(t / a, 1) * np.exp(-t / d)


def _band(x, sr, lo, hi):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    g = 1 / (1 + (lo / np.maximum(f, 1)) ** 8) / (1 + (f / hi) ** 8)
    return np.fft.irfft(X * np.sqrt(g), len(x))


def _sweep(t, f0, f1, tau):
    return np.sin(2 * np.pi * (f1 * t + (f0 - f1) * tau * (1 - np.exp(-t / tau))))


def _metal(t, base, seed):
    r = np.random.default_rng(seed)
    return (
        sum(np.sign(np.sin(2 * np.pi * base * k * t + r.uniform(0, 6))) for k in (2.0, 3.01, 4.16, 5.43, 6.79, 8.21))
        / 6
    )


def voice(name, sr=44100):
    sec = dict(kick=0.5, snare=0.4, tom1=0.6, tom2=0.8, hhc=0.12, hhp=0.1, hho=0.7, crash=2.5, ride=1.8)[name]
    t = np.arange(int(sec * sr)) / sr
    r = np.random.default_rng(abs(hash_(name)))
    n = r.normal(0, 1, len(t))
    if name == "kick":
        y = _sweep(t, 150, 48, 0.035) * _env(t, 0.001, 0.16) + 0.25 * _band(n, sr, 1500, 6000) * _env(t, 0.0005, 0.006)
    elif name == "snare":
        y = 0.55 * (np.sin(2 * np.pi * 185 * t) + 0.6 * np.sin(2 * np.pi * 330 * t)) * _env(
            t, 0.001, 0.07
        ) + 0.45 * _band(n, sr, 1200, 9000) * _env(t, 0.001, 0.11)
    elif name in ("tom1", "tom2"):
        f = 165 if name == "tom1" else 105
        y = _sweep(t, 1.5 * f, f, 0.04) * _env(t, 0.001, 0.2 if name == "tom1" else 0.28) + 0.12 * _band(
            n, sr, 800, 5000
        ) * _env(t, 0.0005, 0.02)
    elif name in ("hhc", "hhp", "hho"):
        y = (
            _band(0.6 * _metal(t, 540, 3) + 0.5 * n, sr, 6500 if name != "hhp" else 4500, 14000)
            * _env(t, 0.0007, dict(hhc=0.03, hhp=0.022, hho=0.22)[name])
            * 1.3
        )
    elif name == "crash":
        y = _band(0.35 * _metal(t, 410, 5) + 0.6 * n, sr, 2500, 13000) * (
            0.6 * _env(t, 0.002, 0.75) + 0.4 * _env(t, 0.001, 0.12)
        )
    else:
        y = 0.5 * _band(_metal(t, 470, 7) + 0.25 * n, sr, 3500, 12000) * _env(t, 0.001, 0.6) + 0.35 * np.sin(
            2 * np.pi * 3150 * t
        ) * _env(t, 0.0005, 0.12)
    return y / np.abs(y).max()


def hash_(s):
    return sum((i + 1) * ord(c) for i, c in enumerate(s))


LEVEL = dict(kick=1.0, snare=0.8, tom1=0.8, tom2=0.85, hhc=0.34, hhp=0.26, hho=0.36, crash=0.5, ride=0.36)


def drums(events, seconds, sr=44100):
    out = np.zeros(int(seconds * sr))
    cache = {}
    ev = sorted((float(t), n, float(l)) for n, t, l in events)
    for i, (t, n, l) in enumerate(ev):
        y = cache.setdefault(n, voice(n, sr)) * LEVEL[n] * (0.15 + 0.85 * l) ** 1.3
        if n == "hho":  # closing the hats chokes the open sound
            c = next((u for u, k, _ in ev[i + 1 :] if k in ("hhc", "hhp", "hho")), None)
            if c is not None:
                s = np.arange(len(y)) / sr - (c - t)
                y = y * np.where(s > 0, np.exp(-np.maximum(s, 0) / 0.015), 1)
        a = int(t * sr)
        if a < 0 or a >= len(out):
            continue
        k = min(len(y), len(out) - a)
        out[a : a + k] += y[:k]
    return 0.5 * np.tanh(1.3 * out)


def piano(notes, seconds, sr=SR):
    """notes: (key 0-87, on, off). Ten slightly stretched harmonics, high ones fading faster."""
    out = np.zeros(int(seconds * sr))
    for k, on, off in notes:
        f0 = 440 * 2 ** ((k - 48) / 12)
        t = np.arange(int((off - on + 0.55) * sr)) / sr
        x = np.zeros(len(t))
        for h in range(1, 10):
            fh = f0 * h * np.sqrt(1 + 4e-4 * h * h)
            if fh < sr / 2.2:
                x += np.sin(2 * np.pi * fh * t) * h**-1.5 * np.exp(-t * (1.0 + 0.5 * h) * (f0 / 262) ** 0.4)
        x *= np.minimum(t / 0.004, 1) * np.where(t < off - on, 1, np.exp(-(t - (off - on)) / 0.11))
        a = int(on * sr)
        x = x[: max(len(out) - a, 0)]
        out[a : a + len(x)] += x
    return out


# loudness and place between the left (0) and right (1) speaker
MIX = dict(piano=(1.0, 0.36), guitar=(0.55, 0.64), drums=(0.40, 0.5))


def mix(result, seconds, sr=SR):
    """Stereo track of a band.perform() result."""
    tracks = {}
    if "piano" in result:
        tracks["piano"] = piano(result["piano"]["heard"], seconds, sr)
    if "guitar" in result:
        tracks["guitar"] = guitar(result["guitar"]["heard"], seconds, sr)
    if "drums" in result:
        tracks["drums"] = drums([(h[1], h[0], h[2]) for h in result["drums"]["hits"]], seconds, sr)
    L = np.zeros((int(seconds * sr), 2))
    for r, x in tracks.items():  # equal loudness first, then level and position
        level, pan = MIX[r]
        x = x[: len(L)] / (np.sqrt(np.mean(x**2)) + 1e-9) * level
        L[: len(x)] += x[:, None] * np.sqrt([1 - pan, pan])
    q = np.arange(int(1.3 * sr)) / sr
    for ch in (0, 1):  # a little room
        ir = np.convolve(np.random.default_rng(1 + ch).normal(0, 1, len(q)) * np.exp(-q / 0.28), np.ones(6) / 6, "same")
        w = fftconvolve(L[:, ch], ir)[: len(L)]
        L[:, ch] += 0.16 * w * np.sqrt(np.mean(L[:, ch] ** 2) / (np.mean(w**2) + 1e-12))
    return 0.8 * L / (np.abs(L).max() + 1e-9)


def save(path, x, sr=SR):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
