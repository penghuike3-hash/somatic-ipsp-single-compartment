"""How well can a passive compartment imitate each neuron, and what does that imply for any test?

For each cell and path this fits both somatic responses (0.5 ms bins) with one passive compartment: a common leak
k <= 0.16 per ms, contacts drawn from the ten templates, onsets within a 2 ms window in each region. The distance is
the Mahalanobis distance under the cell's background covariance, for one sweep per region:
    d^2 = sum over regions of (y - m)' Sigma^-1 (y - m).
Any passive compartment gives a valid ceiling: with N stimulus-blank pairs per region (error covariance 2 Sigma / N) no
test of level 3/64 can exclude it with probability above  Phi( d sqrt(N/2) - z ).  The fit only has to come close.
Kinetics: 'matched' one mixture for both regions; 'R<=x' two mixtures with transform spread <= x; 'free' any template at any onset.
"""

import scipy.linalg as sl
from scipy.optimize import nnls
from scipy.stats import norm
from cells import *

B = 4
NB = N // B
LEVEL = 3 / 64
KS = np.arange(0.01, 0.1601, 0.01)
LAG = 0.25
WIN = 9  # nine onsets span 2 ms
P_START, D_START = (0, 4, 8), tuple(range(0, 21, 2))  # window starts in units of LAG
E = np.load(INPUTS / "noise.npz")
SEG = {int(c): E[str(c)] for c in IDS}


def covariances(nu=10.0):
    """Cell covariance shrunk towards the pooled background shape. The pooled shape is scaled to the cell's variance."""
    unit = [e / np.sqrt((e**2).mean()) for e in SEG.values()]
    pooled = np.concatenate(unit)
    pooled = pooled.T @ pooled / sum(len(u) for u in unit)
    pooled /= np.trace(pooled) / NB
    ans = {}
    for c, e in SEG.items():
        m = len(e)
        own = e.T @ e / m
        lam = nu / (nu + m - 1)
        ans[c] = (1 - lam) * own + lam * pooled * np.trace(own) / NB + 1e-6 * np.trace(own) / NB * np.eye(NB)
    return ans


COV = covariances()
T10 = np.array([template(which=j) for j in range(10)]) * 1.0  # nS, any scale
STARTS = max(max(P_START), max(D_START)) + WIN


def shifted():
    k = round(LAG / DT)
    out = np.zeros((STARTS, 10, N))
    for j in range(STARTS):
        out[j, :, j * k :] = T10[:, : N - j * k]
    return out


COL = shifted()
TRI = np.array(
    [[transform(s) - transform(s, 90.0) for s in S.s] for S in SENS]
)  # triple, frequency, template


def spread(bp, bd):
    r = (TRI @ bd) / (TRI @ bp)
    return (r.max(1) / r.min(1)).max()


def binned(y):
    return y.reshape(*y.shape[:-1], NB, B).mean(-1)


def forward(A, k, q):
    y = 0.0
    out = np.empty(N)
    for j in range(N):
        lam = A[j] / q + k
        inf = A[j] / lam if lam > 0 else 0.0
        p = -np.expm1(-lam * DT)
        out[j] = inf + (y - inf) * (p / (lam * DT) if lam * DT > 1e-12 else 1.0)
        y += p * (inf - y)
    return out


def design(y, k, q, M):
    """Whitened voltage responses of every (onset, template) column around y, and the whitened target."""
    v = 1 / (1 - y / q)
    edge = np.r_[0.0, (y[1:] + y[:-1]) / 2, max(1.5 * y[-1] - 0.5 * y[-2], 0)]
    u = -q * np.log1p(-edge / q)
    area = np.diff(u) + k * y * v * DT
    dec = np.exp(-k * v * DT)
    root = np.sqrt(dec)
    X = np.concatenate([COL.reshape(-1, N) * DT, area[None]])
    x = np.zeros(len(X))
    out = np.empty((len(X), N))
    for j in range(N):
        out[:, j] = x * root[j] + X[:, j] * 0.5
        x = x * dec[j] + X[:, j] * root[j]
    out = binned(out / v) @ M.T
    return out[:-1].reshape(STARTS, 10, NB), out[-1]


def alternate(FP, tp, FD, td, beta, steps, shared=True):
    bp = bd = beta
    for _ in range(steps):
        ap = nnls(np.einsum("jlt,l->tj", FP, bp), tp)[0]
        ad = nnls(np.einsum("jlt,l->tj", FD, bd), td)[0]
        gp, gd = np.einsum("jlt,j->tl", FP, ap), np.einsum("jlt,j->tl", FD, ad)
        if shared:
            b, r = nnls(np.concatenate([gp, gd]), np.r_[tp, td])
            s = b.sum()
            if s <= 0:
                return np.inf, ap, ad, bp, bd
            bp = bd = b / s
            ap, ad = ap * s, ad * s
        else:
            (x, r1), (z, r2) = nnls(gp, tp), nnls(gd, td)
            r = np.hypot(r1, r2)
            if min(x.sum(), z.sum()) <= 0:
                return np.inf, ap, ad, bp, bd
            bp, bd, ap, ad = x / x.sum(), z / z.sum(), ap * x.sum(), ad * z.sum()
    return r, ap, ad, bp, bd


def weights(FP, tp, FD, td, bp, bd):
    ap, r1 = nnls(np.einsum("jlt,l->tj", FP, bp), tp)
    ad, r2 = nnls(np.einsum("jlt,l->tj", FD, bd), td)
    return np.hypot(r1, r2), ap, ad


def job(a):
    i, path, Y, q = a
    if not np.isfinite(Y).all():
        return []
    M = sl.solve_triangular(np.linalg.cholesky(COV[int(IDS[i])]), np.eye(NB), lower=True)
    flat = np.full(10, 0.1)
    des = {k: [design(y, k, q, M) for y in Y] for k in KS}
    best = []

    def exact(k, wp, wd):  # distance of the simulated compartment, no linearisation
        m = [forward(np.einsum("jl,jln->n", w, COL), k, q) for w in (wp, wd)]
        r = [M @ (binned(y) - binned(z)) for y, z in zip(Y, m)]
        return np.sqrt(sum(x @ x for x in r)), max(abs(y - z).max() / y.max() for y, z in zip(Y, m))

    def full(start, alpha, beta):
        w = np.zeros((STARTS, 10))
        w[start : start + WIN] = np.outer(alpha, beta)
        return w

    for k in KS:
        (FP, tp), (FD, td) = des[k]
        for sp in P_START:
            for sd in D_START:
                r = alternate(FP[sp : sp + WIN], tp, FD[sd : sd + WIN], td, flat, 3)
                best.append((r[0], k, sp, sd, r[3]))
    best.sort(key=lambda x: x[0])
    fine = []
    for r0, k, sp, sd, beta in best[:6]:
        (FP, tp), (FD, td) = des[k]
        r = alternate(FP[sp : sp + WIN], tp, FD[sd : sd + WIN], td, beta, 40)
        fine.append((r[0], k, sp, sd, r))
    _, k, sp, sd, r = min(fine, key=lambda x: x[0])
    (FP, tp), (FD, td) = des[k]
    FP, FD = FP[sp : sp + WIN], FD[sd : sd + WIN]
    rows = []
    d, e = exact(k, full(sp, r[1], r[3]), full(sd, r[2], r[4]))
    rows.append(("matched", d, e, k, 1.0))
    s = alternate(FP, tp, FD, td, r[3], 40, shared=False)
    for R in (1.01, 1.02, 1.05):
        lo, hi = 0.0, 1.0
        mix = lambda t: ((1 - t) * r[3] + t * s[3], (1 - t) * r[4] + t * s[4])
        if spread(*mix(1.0)) <= R:
            lo = 1.0
        else:
            for _ in range(40):
                t = (lo + hi) / 2
                lo, hi = (t, hi) if spread(*mix(t)) <= R else (lo, t)
        bp, bd = mix(lo)
        _, ap, ad = weights(FP, tp, FD, td, bp, bd)
        d, e = exact(k, full(sp, ap, bp), full(sd, ad, bd))
        rows.append((f"R<={R:g}", d, e, k, spread(bp, bd)))
    pick = None
    for k in KS:
        tot, ws = 0.0, []
        for (F, t), starts in zip(des[k], (P_START, D_START)):
            c = min(
                ((nnls(F[s0 : s0 + WIN].reshape(WIN * 10, NB).T, t), s0) for s0 in starts),
                key=lambda x: x[0][1],
            )
            w = np.zeros((STARTS, 10))
            w[c[1] : c[1] + WIN] = c[0][0].reshape(WIN, 10)
            ws.append(w)
            tot += c[0][1] ** 2
        if pick is None or tot < pick[0]:
            pick = (tot, k, ws)
    d, e = exact(pick[1], *pick[2])
    rows.append(("free", d, e, pick[1], np.nan))
    return [(IDS[i], LAYER[i], path, *x) for x in rows]


if __name__ == "__main__":
    f = np.load(CACHE / "parameters.npz")
    Y = f["Y"][:, 0].astype(float)  # cell, path, region, time
    jobs = [(i, ("basal", "apical")[j], Y[i, j], 5.0) for i in range(206) for j in range(2)]
    if len(sys.argv) > 1:
        jobs = jobs[: int(sys.argv[1])]
    from multiprocessing import get_context

    with get_context("fork").Pool(WORKERS) as pool:
        out = sum(pool.imap(job, jobs, chunksize=2), [])
    t = pd.DataFrame(
        out,
        columns="cell layer path kinetics distance_one_sweep max_error_fraction_of_peak leak spread".split(),
    )
    za, zb = norm.isf(LEVEL), norm.ppf(0.8)
    for n in (50, 100, 200, 400, 800):
        t[f"ceiling_{n}"] = norm.cdf(t.distance_one_sweep * np.sqrt(n / 2) - za)
    t["pairs_for_80pct"] = 2 * ((za + zb) / t.distance_one_sweep) ** 2
    if len(sys.argv) == 1:
        t.to_csv(DATA / "ceiling_by_cell.csv", index=False, float_format="%.6g")
    s = (
        t.groupby(["path", "kinetics"], sort=False)
        .agg(
            cells=("cell", "size"),
            median_error_pct=("max_error_fraction_of_peak", lambda v: 100 * v.median()),
            **{f"ceiling_{n}": (f"ceiling_{n}", lambda v: 100 * v.mean()) for n in (50, 100, 200, 400, 800)},
            median_pairs_80=("pairs_for_80pct", "median"),
            leak=("leak", "median"),
        )
        .reset_index()
    )
    if len(sys.argv) == 1:
        s.to_csv(DATA / "ceiling_summary.csv", index=False, float_format="%.5g")
    print(s.round(3).to_string())
