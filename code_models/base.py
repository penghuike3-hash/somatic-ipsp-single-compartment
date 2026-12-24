"""Neuron trees, the contrast and its allowances. Needs the folder named in INPUTS (see README.md): cells.csv, conductances.csv, noise.npz, swc/.
Units: mV, ms, nS, pF, um. The driving force is 5 mV unless a response is rescaled first."""

import hashlib, os
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd

INPUTS = Path(os.environ["INPUTS"]).resolve()
Q, T, LAST, T0, KAPPA = 5.0, 100.0, 10.0, 14.0, 0.16
CELLS = (
    pd.read_csv(INPUTS / "cells.csv", float_precision="round_trip").sort_values("cell").reset_index(drop=True)
)
bank = pd.read_csv(INPUTS / "conductances.csv")


# ---------------------------------------------------------------- transforms of the ten published conductances
@lru_cache(None)
def transform(z, start=0.0):
    """Laplace transform at rate z, from time `start` on, one value per conductance."""
    rows = []
    for row in bank.itertuples():
        v = 0.0
        for rise, decay, peak in ((row.r, row.d1, row.w1), (1e-9, row.d2, row.w2)):
            tp = np.log(decay / rise) / (1 / rise - 1 / decay)
            amp = peak / (np.exp(-tp / decay) - np.exp(-tp / rise))
            for c, rate in ((amp, 1 / decay), (-amp, 1 / rise)):
                v += c * np.exp(-(z + rate) * start) / (z + rate)
        rows.append(v)
    return np.array(rows)


def eta(z):
    """Allowance for the end of the recording, Eq. (5) and below."""
    return np.log(np.max((transform(z) - transform(z, T)) / (transform(z) - transform(z, T - LAST))))


def critical(s):
    """J of Theorem 1 for onsets within 2 ms."""
    return 2 * np.log(np.cosh(s[1] - s[0])) + np.dot([eta(v) for v in s], [1, 2, 1])


def mixture_limit(s):
    """Largest contrast between two mixtures of the ten conductances without onset spread. Vertices and edges of their convex hull."""
    f = np.array([transform(v) - transform(v, T - LAST) for v in s])
    pts = (f[[0, 2]] / f[1]).T
    prod = list(pts.prod(1))
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            a, u = pts[i], pts[j] - pts[i]
            if u.prod() < 0:
                t = np.clip(-(a[0] * u[1] + a[1] * u[0]) / (2 * u.prod()), 0, 1)
                prod.append((a + t * u).prod())
    return np.log(max(prod) / min(prod))


# ---------------------------------------------------------------- allowance for sampling, Theorem 2
@lru_cache(None)
def lamp(z, dt):
    """c_s and P_s."""
    c = dt / 2 + dt / np.expm1(z * dt) - 1 / z
    u = np.linspace(0, dt, 257)
    m = -np.expm1(-z * u) / z
    val = (u - m) / z - 0.5 * u * u * (-np.expm1(-z * dt)) / (z * dt) - c * m
    prim = (abs(val).max() + dt / 512 * (z * dt**2 * np.exp(z * dt) / 8) + 1e-11) * np.exp(z * dt)
    return c, min(prim, z * dt**3 * np.exp(z * dt) * (1 / (72 * np.sqrt(3)) + np.expm1(z * dt) / 4))


def env(z, dt, y, k):
    """l and u of Theorem 2 for a peak bound y."""
    V = 1 / (1 - y / Q)
    H = y * V * np.exp(2 * k) / (1 - np.exp(-2))
    B = H + k * V * y
    tv = (z + k * V) * (z + 2 + 2 * k * V) + k * V * B / Q
    c, prim = lamp(z, dt)
    linear = prim * tv
    jensen = dt**2 / np.pi**2 * np.exp(z * dt) * (z * V**2 + 2 * k * V**3) / (2 * Q) * (H + k * y)
    omega = min(
        1.0, np.exp(-z * (T - LAST)) * np.max(transform(0.0) / (transform(z) - transform(z, T - LAST)))
    )
    ell = T - 2 * dt - T0
    m = np.maximum(k, 1 / ell)
    h2 = V * (k + 1 / ell) + k * V**2 * m
    end = omega * np.exp(2 * k * dt) * dt**2 * (h2 / 3 + 2 * V**2 / (2 * Q) * y * m**2 / np.pi**2)
    base = 1 + c * z
    crude = (1 - omega) * np.exp(-z * dt) / V - 0.5 * V * np.exp(2 * k * dt) * omega
    return (
        np.minimum((linear + end + jensen) / base, 1 - crude / base),
        (linear + end + c * k * V * omega) / base,
    )


class Sensor:
    """Weights and allowances for the rates a, a + h, a + 2h and bins of width dt."""

    def __init__(self, a, h, dt=0.5):
        self.s = s = a + h * np.arange(3)
        self.dt = dt
        self.w = w = -np.diff(np.exp(-np.outer(s, np.arange(round(T / dt) + 1) * dt)), axis=1)
        wa = w.copy()
        wa[:, -2:] += np.outer(np.exp(-s * T), [-0.5, 1.5])
        self.W = np.stack([wa, w])
        self.J = critical(s)
        grid = np.arange(500) / 100
        p, q = [], []
        for z in s:
            l, u = env(z, dt, grid, KAPPA)
            p.append(-np.log(np.where(l < 1, 1 - np.minimum(l, 1 - 1e-300), np.inf)))
            p[-1][l >= 1] = np.inf
            q.append(np.log1p(u))
        self.P, self.D = p[0] + p[2] + 2 * q[1], q[0] + q[2] + 2 * p[1]
        bad = ~np.isfinite(np.stack(p)).all(0)
        self.P[bad] = self.D[bad] = np.inf

    def cost(self, Y):
        """Sampling allowance from the largest bin averages (n, 2) of the proximal and distal response."""
        x = Y * np.maximum(np.exp(2 * KAPPA * self.dt), 1 + self.dt / (T - self.dt - T0))
        i = np.minimum(499, np.ceil(x * 100).astype(int)).clip(min=0)
        return self.P[i[:, 0]] + self.D[i[:, 1]]


def conv(a, b):
    r = np.zeros((len(a), a.shape[1] + b.shape[1] - 1))
    for j in range(a.shape[1]):
        r[:, j : j + b.shape[1]] += a[:, j, None] * b
    return r


def clean(X, S):
    """Smallest contrast over the leaks 0 to 0.16 per ms (lower bound from the coefficients of two quartics) minus the onset, truncation and sampling allowances. X (n, 2, bins)."""
    F = np.stack([-Q * np.log1p(-X / Q) @ S.W[0].T, (X / (1 - X / Q)) @ S.w.T], axis=2)
    assert np.min(F) > 0
    F[:, :, 1] = F[:, :, 0] + KAPPA / S.s * F[:, :, 1]

    def term(z):
        return conv(z[:, :, 0], z[:, :, 2]), conv(z[:, :, 1], z[:, :, 1])

    (ap, bp), (ad, bd) = (term(F[:, a]) for a in (0, 1))
    return np.log(conv(ad, bp) / conv(ap, bd)).min(1) - S.J - S.cost(X.max(-1))


# ---------------------------------------------------------------- trees
def tree(cell, stretch, ra):
    """One node per reconstruction point. Depth is multiplied by the shrinkage factor, the first segment of a dendrite is a cylinder, all others are cones."""
    f = INPUTS / "swc" / f"{cell}.swc"
    x = np.loadtxt(f)
    x = x[np.isin(x[:, 1], [1, 3, 4])]

    def parents(x):
        at = {int(v): i for i, v in enumerate(x[:, 0])}
        return np.array([-1] + [at[int(v)] for v in x[1:, 6]], np.int32)

    p = parents(x)
    if not (p[1:] < np.arange(1, len(p))).all():
        kids = [[] for _ in p]
        order = [0]
        for i in range(1, len(p)):
            kids[p[i]].append(i)
        for i in order:
            order.extend(kids[i])
        x = x[order]
        p = parents(x)
    x[:, 4] = x[0, 4] + (x[:, 4] - x[0, 4]) * stretch
    n = len(x)
    length = np.r_[0, np.linalg.norm(x[1:, 2:5] - x[p[1:], 2:5], axis=1)]
    dist = np.zeros(n)
    stem = np.zeros(n, int)
    for j in range(1, n):
        dist[j] = dist[p[j]] + length[j]
        stem[j] = stem[p[j]] if p[j] != 0 else x[j, 1]
    r = x[1:, 5]
    rp = np.where(p[1:] == 0, r, x[p[1:], 5])
    l = length[1:]
    a = np.r_[0.0, 1e5 * np.pi * rp * r / (ra * l)]
    half = np.pi * (r + rp) * np.hypot(l, r - rp) * 0.5
    area = np.r_[4 * np.pi * x[0, 5] ** 2, half] + np.bincount(p[1:], half, minlength=n)
    return dict(
        n=n,
        p=p,
        a=a,
        cap=area * 0.01,
        diag=a + np.bincount(p[1:], a[1:], minlength=n),
        dist=dist,
        stem=stem,
        kind=x[:, 1],
        id=int(cell),
    )


def nine_sites(m, branch):
    """Nine distinct nodes nearest to 10-90 % of the longest path that leaves the soma as this type, and its length."""
    cand = np.flatnonzero(m["stem"] == branch)
    end = cand[np.argmax(m["dist"][cand])]
    path = []
    j = end
    while j > 0:
        path.append(j)
        j = m["p"][j]
    path = np.array(path[::-1])
    d = m["dist"]
    goal = d[end] * np.arange(1, 10) / 10
    site = path[np.argmin(abs(d[path, None] - goal), axis=0)].astype(np.int32)
    if len(set(site)) < 9:
        cost = (d[path, None] - goal) ** 2
        best = np.full_like(cost, np.inf)
        best[:, 0] = cost[:, 0]
        last = len(path)
        for k in range(1, 9):
            best[1:, k] = cost[1:, k] + np.minimum.accumulate(best[:-1, k - 1])
        for k in range(8, -1, -1):
            last = np.argmin(best[:last, k])
            site[k] = path[last]
    return site, d[end]


def make(row, ra=100.0):
    """Node arrays for hold.c: membrane capacitance, conductances to parents, HCN and M densities per capacitance."""
    m = tree(row.cell, row.stretch, ra)
    c = m["cap"]
    ap = m["kind"] == 4
    prof = np.ones(m["n"])
    if ap.any() and row.layer in ("VISp5", "VISp6a", "VISp6b"):
        prof[ap] = np.minimum(30.0, -0.8696 + 2.087 * np.exp(3.6161 * m["dist"][ap] / m["dist"][ap].max()))
    mem = c * np.where(m["kind"] == 1, 1.0, 2.0)
    cap = row.cm * mem
    site, path_um = nine_sites(m, 3)
    return dict(
        m,
        cap=cap,
        diag=m["diag"] + row.leak * mem,
        hv=row.h * c * prof / cap,
        mv=0.0675 * c / cap,
        site=site,
        path_um=path_um,
    )
