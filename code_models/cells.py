"""Cells, contact groups and simulation. Set INPUTS, CACHE and OUT in the environment (see README.md)."""

import ctypes as ct, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_n, "1")
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("OUT", HERE.parent / "tables")).resolve()
DATA.mkdir(parents=True, exist_ok=True)
CACHE = Path(os.environ.get("CACHE", DATA)).resolve()
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import base
from base import CELLS, INPUTS, Sensor, bank, clean, mixture_limit, transform

_lib = ct.CDLL(str(HERE / "hold.so"))
_I, _P, _D = ct.c_int, ct.c_void_p, ct.c_double
_lib.steady.argtypes = [_I] + [_P] * 6 + [_D, _I, _P, _P]
_lib.run.argtypes = [_I] * 3 + [_P] * 9 + [_D, _D, _P]
DT, N = 0.125, 800
IDS, LAYER, DONOR = CELLS.cell.to_numpy(), CELLS.layer.to_numpy(str), CELLS.donor.to_numpy()
FIT = CELLS
Z = dict(k=CELLS.passive_leak.to_numpy())
WORKERS = os.cpu_count()


def template(n=N, dt=DT, which=None):
    """Bin averages of the ten fitted conductances in nS, or of their mean."""
    edge = np.arange(n + 1) * dt
    raw = []
    for r in bank.itertuples():
        y = 0
        for up, down, w in ((r.r, r.d1, r.w1), (1e-9, r.d2, r.w2)):
            tp = np.log(down / up) * up * down / (down - up)
            y = (
                y
                + w
                / (np.exp(-tp / down) - np.exp(-tp / up))
                * (-down * np.diff(np.exp(-edge / down)) + up * np.diff(np.exp(-edge / up)))
                / dt
            )
        raw.append(y)
    raw = np.array(raw)
    return raw.mean(0) if which is None else raw[which]


def model(i, ra=100.0, cap_scale=1.0, channels=True):
    m = base.make(CELLS.iloc[i], ra)
    m = dict(m, cap=m["cap"] * cap_scale, hv=m["hv"] / cap_scale, mv=m["mv"] / cap_scale)
    if not channels:
        m["hv"] = np.zeros(m["n"])
        m["mv"] = np.zeros(m["n"])
    for k in ("a", "cap", "diag", "hv", "mv"):
        m[k] = np.ascontiguousarray(m[k], float)
    m["p"] = np.ascontiguousarray(m["p"], np.int32)
    return m


def _ptr(m, keys):
    return [m[k].ctypes.data for k in keys.split()]


def hold(m, V, mode="soma"):
    """Steady state with the soma at V mV. mode 'uniform' or 'soma'. Returns relative voltages and injected pA."""
    v = np.empty(m["n"])
    inj = np.zeros(1)
    bad = _lib.steady(
        m["n"], *_ptr(m, "p a cap diag hv mv"), V + 70.0, int(mode == "soma"), v.ctypes.data, inj.ctypes.data
    )
    if bad:
        raise ArithmeticError(("steady state", m["id"], V, mode, bad))
    return v, inj[0]


def respond(m, sites, g, v0, E, dt=DT):
    """Somatic deviation from its steady value towards E, in mV. g: (time,) shared by all sites or (time, sites)."""
    sites = np.ascontiguousarray(sites, np.int32)
    w = np.ascontiguousarray(np.repeat(g[:, None], len(sites), 1) if g.ndim == 1 else g, float)
    out = np.empty(len(w))
    bad = _lib.run(
        m["n"],
        len(w),
        len(sites),
        m["p"].ctypes.data,
        sites.ctypes.data,
        *_ptr(m, "a cap diag hv mv"),
        v0.ctypes.data,
        w.ctypes.data,
        dt,
        E + 70.0,
        out.ctypes.data,
    )
    if bad:
        raise ArithmeticError(("run", m["id"], bad))
    return out * np.sign((E + 70.0) - v0[0])


def longest_path(m, kind):
    """Nine distinct nodes at 10-90 % of the longest path of that type (3 basal, 4 apical), and its length."""
    if kind == 3:
        return m["site"], m["path_um"]
    parent, dist = m["p"], m["dist"]
    tips = np.setdiff1d(np.arange(1, m["n"]), parent)
    tips = tips[m["kind"][tips] == kind]
    if not len(tips):
        return None
    j = tips[np.argmax(dist[tips])]
    end = dist[j]
    path = []
    while j > 0:
        path.append(j)
        j = parent[j]
    path = np.array(path[::-1])
    s = np.array([path[np.argmin(abs(dist[path] - end * f))] for f in np.arange(1, 10) / 10], np.int32)
    return (s, end) if len(set(s)) == 9 else None


# Distance bins of the contact groups (name, SWC types of the path, limits in um) and draws per bin, for 01_locations.py and 08_cable.py
BINS = (
    [("peri", (3, 4), 0, 40)]
    + [("basal", (3,), a, b) for a, b in ((40, 80), (80, 120), (120, 160), (160, 200), (200, 260))]
    + [
        ("apical", (4,), a, b)
        for a, b in ((40, 100), (100, 200), (200, 300), (300, 400), (400, 500), (500, 600), (600, 800))
    ]
)
DRAWS = 4


def random_group(m, kinds, lo, hi, rng, k=4):
    """k distinct nodes with path distance in (lo, hi], chosen with probability proportional to dendritic length."""
    d = m["dist"]
    length = np.r_[0.0, d[1:] - d[m["p"][1:]]]
    pick = np.flatnonzero(np.isin(m["kind"], kinds) & (d > lo) & (d <= hi) & (length > 0))
    if len(pick) < 3 * k:
        return None
    return np.sort(rng.choice(pick, k, replace=False, p=length[pick] / length[pick].sum())).astype(np.int32)


def everyone(fun, jobs=None):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fun, range(206) if jobs is None else jobs))


# ------------------------------------------------------------- noiseless readouts
SENS = [Sensor(0.06, 0.14, dt=DT)]
H = np.array([0.14])
FREE = np.array([mixture_limit(s.s) for s in SENS])  # the slow rates 0.06, 0.20, 0.34 per ms


def scores(P, D, q=5.0):
    """Contrast at the slow rates minus the 2 ms onset, truncation and sampling allowances. P, D: (..., 800)."""
    P, D = np.broadcast_arrays(P, D)
    X = np.stack([P, D], -2) * 5.0 / q
    shape = X.shape[:-2]
    X = X.reshape(-1, 2, N)
    out = np.full((len(X), len(SENS)), np.nan)
    good = np.isfinite(X).all((1, 2)) & (X.max(-1) > 0).all(1) & (X.max((1, 2)) < 4.9)
    for j, S in enumerate(SENS):
        if good.any():
            try:
                out[good, j] = clean(X[good], S)
            except AssertionError:
                for i in np.flatnonzero(good):
                    try:
                        out[i, j] = clean(X[i : i + 1], S)[0]
                    except AssertionError:
                        pass
    return out.reshape(*shape, len(SENS))


def r_low(s, W=2.0):
    s = s + 2 * np.log(np.cosh(H)) - 2 * np.log(np.cosh(H * W / 2))
    return np.exp(np.maximum(np.max(s, -1), 0) / 2)


def free_excluded(s):
    return (s - FREE).max(-1) > 1e-9


# ------------------------------------------------------------- limits on the spread R, one place for all scripts
def rate_name(a, h):
    """Name of the rates a, a + h, a + 2h per ms in the tables, e.g. '0.06, 0.20, 0.34'."""
    return ", ".join(f"{a + k * h:.2f}" for k in range(3))


def five_percent_limit(x):
    """Spread that single compartments exceed in 5 % of the cases x (all cells, both paths and all pairs of recorded conductances)."""
    return np.nanquantile(x, 0.95, method="higher")


def limits(name):
    """(5 % limit, mixture limit) of a set of rates. The first was saved by 10_triples.py, the second is base.mixture_limit."""
    t = pd.read_csv(DATA / "triples.csv", float_precision="round_trip").set_index("rates").loc[name]
    assert t.R_at_5pct.nunique() == 1, "one 5 % limit for both paths expected"
    a, b = (float(v) for v in name.split(",")[:2])
    return t.R_at_5pct.iloc[0], np.exp(mixture_limit(np.array([a, b, 2 * b - a])) / 2)


def above(r, limit):
    """Does a spread exceed a limit? One tolerance for all scripts. Unusable cases (NaN) count as no."""
    return np.asarray(r) > limit + 1e-6


def half_width(y, dt=DT):
    k = y.argmax()
    half = y[k] / 2
    on = np.flatnonzero(y >= half)
    lo, hi = on[0], on[-1]
    if hi + 1 >= len(y):
        return np.nan
    left = lo - (y[lo] - half) / (y[lo] - y[lo - 1]) if lo else 0
    return (hi + (y[hi] - half) / (y[hi] - y[hi + 1]) - left) * dt


def lobe_width(y, dt=DT):
    """Half-width of the lobe that contains the peak. It differs from half_width only if the response oscillates (strong HCN current)."""
    k = y.argmax()
    after = np.flatnonzero(y[k:] < y[k] / 2)
    if not len(after):
        return np.nan
    z = y.copy()
    z[k + after[0] :] = np.minimum(z[k + after[0] :], y[k + after[0]])
    before = np.flatnonzero(y[:k] < y[k] / 2)
    if len(before):
        z[: before[-1] + 1] = np.minimum(z[: before[-1] + 1], y[before[-1]])
    return half_width(z, dt)


def rise_time(y, dt=DT):
    z = np.r_[0.0, y[: y.argmax() + 1]] / y.max()
    z = np.maximum.accumulate(z)
    t = [np.interp(f, z, np.arange(len(z))) for f in (0.1, 0.9)]
    return (t[1] - t[0]) * dt
