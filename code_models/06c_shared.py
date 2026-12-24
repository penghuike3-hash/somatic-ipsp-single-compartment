"""Noisy averages for pairs of recorded conductances, shared by the comparisons of rules and of frequencies."""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
N6 = import_module("06_noise")
K, NB, BIN = 10, 200, 0.5
a, b = np.array([(a, b) for a in range(K) for b in range(K) if a != b]).T


def averages(cell, y, n, rng, rep):
    """y (2 regions, 10 kinetics, 200). Proximal and distal averages of n stimulus-minus-blank pairs, rep x 90 experiments."""
    P, D = np.tile(y[0][a], (rep, 1)), np.tile(y[1][b], (rep, 1))
    m = len(P)
    if np.isfinite(n):
        e = N6.SEG[cell]
        p = np.full(len(e), 1 / len(e))
        f = lambda: (rng.multinomial(int(n), p, m) - rng.multinomial(int(n), p, m)) @ e / n
        P, D = P + f(), D + f()
    return P, D


def shape(y):
    """Half-width and 10-90 and 20-80 % rise time of rows of y in 0.5 ms bins after a 1.5 ms running mean, from crossings nearest the peak."""
    z = np.apply_along_axis(lambda v: np.convolve(v, np.ones(3) / 3, "same"), 1, y)
    n = len(z)
    k = z.argmax(1)
    pk = z.max(1)
    t = np.arange(NB)
    ok = pk > 0

    def before(f):
        low = (z < f * pk[:, None]) & (t < k[:, None])
        i = np.where(low.any(1), NB - 1 - low[:, ::-1].argmax(1), -1)
        u = np.where(i >= 0, z[np.arange(n), i], 0.0)
        w = z[np.arange(n), i + 1]
        return i + np.clip((f * pk - u) / np.where(w > u, w - u, np.inf), 0, 1)

    def after(f):
        low = (z < f * pk[:, None]) & (t > k[:, None])
        i = np.where(low.any(1), low.argmax(1), NB - 1)
        w = z[np.arange(n), i - 1]
        v = z[np.arange(n), i]
        return i - 1 + np.clip((w - f * pk) / np.where(w > v, w - v, np.inf), 0, 1)

    out = np.stack([after(0.5) - before(0.5), before(0.9) - before(0.1), before(0.8) - before(0.2)], 1) * BIN
    out[~ok] = np.nan
    return np.maximum(out, 0.05)


def contrasts(P, D, sensors, ks=np.linspace(0, 0.16, 9)):
    """Smallest contrast over the leaks for each frequency triple; minus infinity where a transform is not positive."""
    X = np.minimum(np.stack([P, D], 1), 4.9)
    v = 1 / (1 - X / 5)
    q = -5 * np.log1p(-X / 5)
    xv = X * v
    out = np.full((len(X), len(sensors)), np.inf)
    for c, S in enumerate(sensors):
        F0, F1 = q @ S.W[0].T, xv @ S.w.T / S.s
        ok = np.ones(len(X), bool)
        for k in ks:
            F = F0 + k * F1
            ok &= (F > 0).all((1, 2))
            F = np.where(F > 0, F, 1.0)
            out[:, c] = np.minimum(out[:, c], np.log(F[:, 1] / F[:, 0]) @ np.array([1.0, -2.0, 1.0]))
        out[~ok, c] = -np.inf
    return out
