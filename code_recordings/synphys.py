"""Averaged inhibitory postsynaptic potentials from the Allen Synaptic Physiology database (release 2.1, small file).

One number per synapse: C = ln V(s-) + ln V(s+) - 2 ln V(s0), V the Laplace transform of the averaged potential from the presynaptic
spike on. In one passive compartment V(s) = Z(s) G(s) with the same Z for all inputs, so the difference of C between two synapses on the
same cell depends on their conductances alone. Everything else here is the baseline, the end of the window and the error of C.
"""

import io, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import toeplitz
from scipy.optimize import least_squares

DT, NPRE = 0.05, 170
G3 = np.array([1.0, -2.0, 1.0])  # ms; samples of baseline used for the noise model
RATES = {
    "slow": np.array([0.06, 0.20, 0.34]),
    "middle": np.array([0.1, 0.3, 0.5]),
    "fast": np.array([0.2, 0.4, 0.6]),
}


def model_limits(folder):
    """5 % limit and mixture limit on the spread R for each set of rates, computed by code_models/10_triples.py."""
    t = pd.read_csv(Path(folder) / "triples.csv").drop_duplicates("rates").set_index("rates")
    out = {}
    for lab, s in RATES.items():
        x = t.loc[", ".join(f"{v:.2f}" for v in s)]
        out[lab] = (x.R_at_5pct, x.free_limit)
    return out


def array(b):
    return (
        np.zeros(0) if b is None or len(b) < 90 else np.load(io.BytesIO(b), allow_pickle=False).astype(float)
    )


def load(path, species="mouse"):
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    S = pd.read_sql(
        """select s.id syn, p.experiment_id ex, p.pre_cell_id pre, p.post_cell_id post, p.distance, c1.cre_type pre_cre, c1.target_layer pre_layer,
        c2.cre_type post_cre, c2.cell_class post_class, c2.target_layer post_layer, s.latency from synapse s join pair p on s.pair_id=p.id join cell c1 on p.pre_cell_id=c1.id
        join cell c2 on p.post_cell_id=c2.id join experiment e on p.experiment_id=e.id join slice l on e.slice_id=l.id where s.synapse_type='in' and l.species=?""",
        con,
        params=(species,),
    )
    A = pd.read_sql(
        """select id fit, synapse_id syn, holding, fit_xoffset, fit_yoffset, fit_amp, fit_rise_time, fit_decay_tau, fit_exp_amp, fit_exp_tau, nrmse, manual_qc_pass, avg_data d,
        avg_data_start_time t0, n_averaged_responses nav from avg_response_fit where synapse_id is not null and clamp_mode='ic'""",
        con,
    ).merge(S, on="syn")
    R = pd.read_sql(
        "select synapse_id syn, ic_avg_data d, ic_avg_data_start_time t0, ic_decay_tau fit_decay_tau from resting_state_fit where synapse_id is not null",
        con,
    ).merge(S, on="syn")
    for t in (A, R):
        t["post_class"] = t.post_class.fillna("unknown")
        t["y"] = t.pop("d").map(array)
        t["win"] = t.t0 * 1e3 + t.y.map(len) * DT
        t["tau"] = (t.fit_decay_tau.astype(float) * 1e3).fillna(15.0).clip(5, 40)
    n0 = len(A)
    A = A[(A.manual_qc_pass == 1) & (A.fit_amp < 0) & (A.win >= 15)].reset_index(drop=True)
    R = R[R.win >= 8.5].reset_index(drop=True)
    print(
        f"{len(S)} inhibitory synapses, {n0} averaged traces, {len(A)} pass the database's quality control and last at least 15 ms ({A.syn.nunique()} synapses)"
    )
    return A, R


def noise_model(A):
    """Autocovariance of the averaged noise, in units of the variance of the baseline without its straight-line trend. Pooled over traces."""
    x = np.stack([np.ones(NPRE), np.linspace(-1, 1, NPRE)])
    H = np.eye(NPRE) - x.T @ np.linalg.solve(x @ x.T, x)
    L = []
    for r in A.itertuples():
        t = r.t0 * 1e3 + np.arange(r.y.size) * DT
        b = r.y[(t > -9.2) & (t < -0.5)][:NPRE]
        if len(b) == NPRE:
            b = H @ b
            L.append(b / b.std())
    L = np.array(L)
    emp = np.array([(L[:, : NPRE - k] * L[:, k:]).mean() for k in range(NPRE)])
    cov = lambda p, n: toeplitz(
        np.exp(p[0]) * np.exp(-np.arange(n) * DT / np.exp(p[1]))
        + np.exp(p[2]) * np.exp(-np.arange(n) * DT / np.exp(p[3]))
    )
    pred = lambda p: (lambda M: np.array([np.diagonal(M, k).mean() for k in range(NPRE)]))(
        H @ cov(p, NPRE) @ H
    )
    f = least_squares(
        lambda p: (pred(p) - emp)[:140],
        np.log([0.3, 0.3, 1.0, 8.0]),
        bounds=(np.log([1e-4, 0.05, 1e-4, 1.5]), np.log([5, 1.5, 20, 40])),
    )
    K = cov(f.x, 1100)
    K /= np.trace(H @ K[:NPRE, :NPRE] @ H) / NPRE
    print(
        "noise model: amplitudes and time constants",
        np.exp(f.x).round(3),
        "rms misfit of the autocorrelation",
        np.sqrt(np.mean(f.fun**2)).round(3),
    )
    return K


def contrast(y, t0, tau, s, K, baseline="regress", end=18.0, start=0.0):
    """C and its standard error. baseline 'regress': constant plus the tail of earlier pulses, exp(-t/tau), fitted to the 8.5 ms before the spike;
    'flat': constant. Beyond the window the potential continues as exp(-t/tau) from the mean of its last 2 ms. NaN when a transform is not positive.
    """
    t = t0 * 1e3 + np.arange(y.size) * DT
    pre, post = (t > -9) & (t < -0.5), (t >= start) & (t < end)
    n = y.size
    W = np.zeros((len(s), n))
    W[:, post] = np.exp(-np.outer(s, t[post])) * DT
    last = t[post][-1]
    tail = post & (t > last - 2)
    W[:, tail] += (np.exp(-s * last) / (s + 1 / tau))[:, None] / tail.sum()
    B = np.ones((1, n)) if baseline == "flat" else np.stack([np.ones(n), np.exp(-t / tau)])
    X = B[:, pre]
    W[:, pre] -= (W @ B.T) @ np.linalg.solve(X @ X.T, X)
    z = -y * 1e3
    g = W @ z
    q = np.polyfit(t[pre], z[pre], 1)
    sd = (z[pre] - np.polyval(q, t[pre])).std()
    c = G3 / np.where(g > 0, g, np.nan)
    return (np.log(g) @ G3, sd * np.sqrt(c @ W @ K[:n, :n] @ W.T @ c)) if (g > 0).all() else (np.nan, np.nan)


def crossings(y, t0, tau):
    """Peak (mV), 20-80 % rise time and half-width (ms) after removing the same baseline and a 0.25 ms running mean."""
    t = t0 * 1e3 + np.arange(y.size) * DT
    pre = (t > -9) & (t < -0.5)
    B = np.stack([np.ones(y.size), np.exp(-t / tau)])
    X = B[:, pre]
    z = -y * 1e3
    z = z - (np.linalg.solve(X @ X.T, X @ z[pre])) @ B
    z = np.convolve(z, np.ones(5) / 5, "same")
    k = (t > 0.3) & (t < min(18, t[-1] - 3 * DT))
    u, v = t[k], z[k]
    m = v.argmax()
    p = v[m]
    if p <= 0:
        return np.nan, np.nan, np.nan

    def left(f):
        b = np.flatnonzero(v[:m] < f * p)
        return u[b[-1]] if b.size else np.nan

    a = np.flatnonzero(v[m:] < 0.5 * p)
    return p, max(left(0.8) - left(0.2), DT), (u[m + a[0]] - left(0.5)) if a.size else np.inf


def table(A, K, rates=RATES, **kw):
    """One row per synapse; the two holding voltages are averaged with inverse-variance weights."""
    A = A.copy()
    for lab, s in rates.items():
        A[f"C_{lab}"], A[f"se_{lab}"] = np.array(
            [contrast(r.y, r.t0, r.tau, s, K, **kw) for r in A.itertuples()]
        ).T
    A["peak"], A["rise"], A["width"] = np.array([crossings(r.y, r.t0, r.tau) for r in A.itertuples()]).T
    rows = []
    for syn, g in A.groupby("syn"):
        r = g.sort_values("nav").iloc[-1]
        o = dict(
            syn=syn,
            ex=r.ex,
            pre=r.pre,
            post=r.post,
            pre_cre=r.pre_cre,
            post_cre=r.post_cre,
            post_class=r.post_class,
            post_layer=r.post_layer,
            distance_um=r.distance * 1e6,
            peak=r.peak,
            rise=r.rise,
            width=r.width,
            sweeps=g.nav.sum(),
        )
        for lab in rates:
            c, e = g[f"C_{lab}"].to_numpy(), g[f"se_{lab}"].to_numpy()
            k = np.isfinite(c) & np.isfinite(e)
            w = 1 / e[k] ** 2
            o[f"C_{lab}"], o[f"se_{lab}"] = (
                ((c[k] * w).sum() / w.sum(), w.sum() ** -0.5) if k.any() else (np.nan, np.nan)
            )
        rows.append(o)
    return pd.DataFrame(rows), A


def pairs(Y, limit=0.1, lab="fast"):
    """All pairs of inhibitory inputs on the same cell; second minus first, ordered PV, SST, other."""
    order = {"pvalb": 0, "sst": 1}
    rows = []
    for post, g in Y[Y[f"se_{lab}"] < limit].groupby("post"):
        g = g.assign(o=g.pre_cre.map(order).fillna(2)).sort_values(["o", "pre_cre", "syn"]).to_dict("records")
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                p, q = g[i], g[j]
                o = dict(
                    post=post,
                    ex=p["ex"],
                    post_class=p["post_class"],
                    post_cre=p["post_cre"],
                    post_layer=p["post_layer"],
                    pair=f"{p['pre_cre']}-{q['pre_cre']}",
                    syn1=p["syn"],
                    syn2=q["syn"],
                    peak1=p["peak"],
                    peak2=q["peak"],
                    d_log_rise=np.log(q["rise"] / p["rise"]),
                    d_log_width=(
                        np.log(q["width"] / p["width"]) if np.isfinite(p["width"] + q["width"]) else np.nan
                    ),
                )
                for l in RATES:
                    o[f"d_{l}"], o[f"se_{l}"] = q[f"C_{l}"] - p[f"C_{l}"], np.hypot(
                        p[f"se_{l}"], q[f"se_{l}"]
                    )
                rows.append(o)
    return pd.DataFrame(rows)
