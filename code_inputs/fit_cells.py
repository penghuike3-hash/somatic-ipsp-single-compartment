"""cells.csv: capacitance, HCN density and leak of each cell, fitted to its responses to hyperpolarizing current steps.

Model: the tree of base.py (axial resistivity 100 Ohm cm, dendritic membrane doubled for spines, depth multiplied by the shrinkage
factor) with leak, HCN and M current. The HCN density of the apical dendrite grows with distance in layers 5 and 6. HCN reverses at
-45 mV and M at -85 mV. step.c holds every compartment at the recorded baseline before the step and then integrates the full voltage-
dependent currents.
Fit: the sweep closest to 50 pA is held out, all others are fitted together by least squares in 1 ms bins, with weight 3 for the first
100 ms. Free: specific capacitance cm (0.8-1.1 uF/cm2), proximal HCN density h (0-0.20 mS/cm2) and leak (1/ms per unit of cm = 1
capacitance, 1e-5 to 4). The search starts at cm = 1, h = 0.05 and the leak given by the steady-state resistance, on a tree whose
unbranched stretches were merged to nodes about 55 um apart. fit_tau and record_tau (ms) come from an exponential fitted to
the held-out sweep between 10 % and 100 % of its peak, in the full tree and in the recording. passive_leak (1/ms) is the inverse time
constant of one passive compartment fitted to the same sweeps with the same weights.
Usage: python3 fit_cells.py STEPS_NPZ RESULT_CSV [use every n-th cell]. INPUTS as for code_models, with cells.csv and conductances.csv.
"""

import ctypes as ct, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code_models"))
import numpy as np, pandas as pd
from scipy.optimize import least_squares, minimize_scalar
import base

SO = HERE / "step.so"
subprocess.run(
    ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", SO, HERE / "step.c", "-lm"], check=True
)
lib = ct.CDLL(str(SO))
I, P, D = ct.c_int, ct.c_void_p, ct.c_double
lib.fill.argtypes, lib.fill.restype = [P, D], None
lib.inject.argtypes = [I, I] + [P] * 7 + [D, D, D, P]
GATE = {}
for dt in (0.5, 1.0):
    GATE[dt] = np.empty((24001, 4))
    lib.fill(GATE[dt].ctypes.data, dt)
W = np.r_[np.full(100, 3.0), np.ones(900)]


def merge(m, spacing=55.0):
    """Keep soma, tips, branch points and the nine sites. The membrane between them goes to both neighbours by axial resistance."""
    p, a, n = m["p"], m["a"], m["n"]
    fixed = np.bincount(p[1:], minlength=n) != 1
    fixed[0] = True
    fixed[m["site"]] = True
    u = (m["area"][:, 0] / 0.01) / (
        2 * np.pi * 0.6
    )  # length of a cylinder of radius 0.6 um with the same area
    line = np.zeros(n)
    for i in range(1, n):
        d = line[p[i]] + 0.5 * (u[i] + u[p[i]])
        if d >= spacing:
            fixed[i] = True
        if not fixed[i]:
            line[i] = d
    keep = np.flatnonzero(fixed)
    at = np.full(n, -1)
    at[keep] = np.arange(len(keep))
    area, b, parent = m["area"][keep].copy(), np.zeros(len(keep)), np.zeros(len(keep), np.int32)
    parent[0] = -1
    for j, i in enumerate(keep[1:], 1):
        between, r = [], 0.0
        while True:
            r += 1 / a[i]
            i = p[i]
            if fixed[i]:
                break
            between.append((i, r))
        parent[j], b[j] = at[i], 1 / r
        for i2, r2 in between:
            area[at[i]] += m["area"][i2] * r2 / r
            area[j] += m["area"][i2] * (1 - r2 / r)
    return dict(n=len(keep), p=parent, a=b, area=np.ascontiguousarray(area))


def model(m, cm, h, leak):
    """Arrays for step.c. Columns of area: membrane, membrane with spines, membrane times relative HCN density."""
    c, mem, hcn = m["area"].T
    cap = cm * mem
    axial = m["a"] + np.bincount(m["p"][1:], m["a"][1:], minlength=m["n"])
    return [
        np.ascontiguousarray(v)
        for v in (m["p"], m["a"], cap, axial + leak * mem, h * hcn / cap, 0.0675 * c / cap)
    ]


def respond(arrays, rest, amp, dt=1.0):
    y = np.empty(round(1000 / dt))
    bad = lib.inject(
        len(arrays[0]),
        len(y),
        *(v.ctypes.data for v in arrays),
        GATE[dt].ctypes.data,
        dt,
        rest,
        amp,
        y.ctypes.data,
    )
    if bad:
        raise ArithmeticError(bad)
    return y


def time_constant(v):
    hi = int(np.argmax(v))
    z = v[np.argmax(v >= 0.1 * v[hi]) : hi + 1]
    if len(z) < 5:
        return np.nan
    z = z - z.mean()

    def err(tau):
        u = np.exp(-np.arange(len(z)) / tau)
        u -= u.mean()
        return -np.dot(z, u) ** 2 / np.dot(u, u)

    return minimize_scalar(err, method="bounded", bounds=(0.2, 200.0), options={"xatol": 0.001}).x


def fit(row, Y):
    unit = base.make(
        SimpleNamespace(cell=row.cell, stretch=row.stretch, layer=row.layer, cm=1.0, h=1.0, leak=0.0)
    )
    mem = unit["cap"]
    full = dict(
        n=unit["n"],
        p=np.ascontiguousarray(unit["p"], np.int32),
        a=np.ascontiguousarray(unit["a"]),
        site=unit["site"],
    )
    full["area"] = np.stack([unit["mv"] * mem / 0.0675, mem, unit["hv"] * mem], 1)
    small = merge(full)
    test = min(range(len(Y)), key=lambda k: (abs(round(Y[k, 2]) - 50), round(Y[k, 2]), Y[k, 0]))
    train = np.delete(Y, test, 0)
    natural = lambda x: (x[0], 0.2 * x[1], np.exp(x[2]))

    def error(x):
        m = model(small, *natural(x))
        try:
            return np.concatenate([(respond(m, y[1], y[2]) - y[3:]) * W for y in train])
        except ArithmeticError:
            return np.full(len(train) * 1000, 1000.0)

    R = np.sum(train[:, 2] * train[:, -100:].mean(1)) / np.dot(train[:, 2], train[:, 2])
    start = [1.0, 0.25, np.log(np.clip(1 / max(R, 0.005) / mem.sum(), 0.008, 1.0))]
    bounds = ([0.8, 0.0, np.log(1e-5)], [1.1, 1.0, np.log(4.0)])
    best = least_squares(error, start, bounds=bounds, diff_step=1e-4, max_nfev=35, ftol=1e-7, xtol=1e-6)
    cm, h, leak = natural(best.x)
    held = respond(model(full, cm, h, leak), Y[test, 1], Y[test, 2], 0.5).reshape(-1, 2).mean(1)
    t = np.arange(1000) + 0.5
    rc = least_squares(
        lambda x: ((train[:, 2, None] * x[0] * (1 - np.exp(-t / x[1])) - train[:, 3:]) * W).ravel(),
        [0.15, 20.0],
        bounds=([0.001, 0.2], [2.0, 200.0]),
    )
    return cm, h, leak, time_constant(held), time_constant(Y[test, 3:]), 1 / rc.x[1]


if __name__ == "__main__":
    cells = pd.read_csv(
        Path(__file__).resolve().parent.parent / "inputs" / "cell_list.csv", float_precision="round_trip"
    )
    cells["stretch"] = cells.shrinkage_factor.fillna(1.0)
    cells = cells.iloc[:: int(sys.argv[3]) if len(sys.argv) > 3 else 1]
    steps = np.load(sys.argv[1])
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        out = list(ex.map(lambda r: fit(r, steps[str(r.cell)]), list(cells.itertuples())))
    names = "cm h leak fit_tau record_tau passive_leak".split()
    d = pd.concat([cells.reset_index(drop=True), pd.DataFrame(out, columns=names)], axis=1)
    d = d[["cell", "layer", "donor", "stretch", *names, "swc_sha256"]]
    d.to_csv(sys.argv[2], index=False)
    old = pd.read_csv(base.INPUTS / "cells.csv", float_precision="round_trip").set_index("cell").loc[d.cell]
    for k in names:
        print(
            f"{k:13s} largest difference from cells.csv {np.nanmax(abs(d[k].to_numpy() - old[k].to_numpy())):.2g}"
        )
