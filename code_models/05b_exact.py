"""Exact passive explanations with unrestricted conductance waveforms.

For a leak k, the conductance drive that makes a passive compartment follow a recorded response y exactly is
A(t) = a'(t) + k b(t). If A >= 0 in both regions, the compartment reproduces both responses and no test on these two
responses can exclude it without knowledge of the local kinetics. Among all such k this gives the smallest transform spread
R between the two implied waveforms (relative latency free, no onset dispersion). It is an upper end for the tolerance:
R_low (a lower bound that allows 2 ms dispersion) <= smallest sufficient spread <= R_exact.
Negative parts of A are cut and the compartment is simulated again. The remaining voltage error is reported.
"""

from cells import *
from scipy.optimize import minimize_scalar

KG = np.arange(0, 0.16001, 0.002)


def follow(A, k):
    y = np.zeros(A.shape[:-1])
    out = np.empty(A.shape)
    for j in range(A.shape[-1]):
        lam = A[..., j] / 5 + k
        lam = np.maximum(lam, 1e-12)
        inf = A[..., j] / lam
        p = -np.expm1(-lam * DT)
        f = p / (lam * DT)
        out[..., j] = inf + (y - inf) * f
        y = y + p * (inf - y)
    return out


def spread(rho):
    """rho: (triple, frequency) ratios. Smallest common spread over the relative latency."""
    s = np.array([S.s for S in SENS])
    f = lambda d: (np.ptp(np.log(rho) + d * s, axis=1)).max()
    g = np.linspace(-15, 15, 121)
    v = [f(d) for d in g]
    i = int(np.argmin(v))
    r = minimize_scalar(f, bounds=(g[max(i - 1, 0)], g[min(i + 1, 120)]), method="bounded")
    return np.exp(min(r.fun, v[i])), r.x


def one(Y):
    edge = np.concatenate(
        [np.zeros((2, 1)), (Y[:, 1:] + Y[:, :-1]) / 2, 1.5 * Y[:, -1:] - 0.5 * Y[:, -2:-1]], 1
    )
    u = -5 * np.log1p(-edge / 5)
    b = Y / (1 - Y / 5)
    w = {}
    A = np.diff(u)[None] / DT + KG[:, None, None] * b
    C = np.maximum(A, 0)
    neg = (np.minimum(A, 0).sum(-1) / C.sum(-1)).min(1) * -1
    err = np.stack([abs(follow(C[i], k) - Y).max(-1) / Y.max(-1) for i, k in enumerate(KG)]).max(1)
    R = np.full(len(KG), np.nan)
    lat = R.copy()
    for i in range(len(KG)):
        L = np.array(
            [[C[i] @ (np.exp(-s * np.arange(N) * DT) * -np.expm1(-s * DT) / s) for s in S.s] for S in SENS]
        )  # triple, frequency, region
        R[i], lat[i] = spread(L[..., 1] / L[..., 0])
    ans = []
    for tol in (0.001, 0.01, 0.02):
        ok = err <= tol
        i = np.flatnonzero(ok)[np.argmin(R[ok])] if ok.any() else -1
        ans += [R[i], KG[i], lat[i]] if ok.any() else [np.nan] * 3
    return ans + [err.min()]


if __name__ == "__main__":
    Y = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
    rows = []
    for j, path in enumerate(("basal", "apical")):
        idx = np.flatnonzero(np.isfinite(Y[:, j]).all((1, 2)))
        s = scores(Y[idx, j, 0], Y[idx, j, 1])
        got = everyone(lambda i: one(Y[i, j]), idx)
        for i, x, g in zip(idx, s, got):
            rows.append((IDS[i], LAYER[i], path, r_low(x), r_low(x, 0.0), *g))
    t = pd.DataFrame(
        rows,
        columns=["cell", "layer", "path", "R_low", "R_low_synchronous"]
        + [f"{a}_{b}" for b in ("0p1pct", "1pct", "2pct") for a in ("R_exact", "leak", "latency_ms")]
        + ["smallest_error"],
    )
    t.to_csv(DATA / "exact_by_cell.csv", index=False, float_format="%.6g")
    s = (
        t.groupby("path", sort=False)
        .apply(
            lambda d: pd.Series(
                dict(
                    cells=len(d),
                    reproduced_within_0p1pct=d.R_exact_0p1pct.notna().sum(),
                    reproduced_within_1pct=d.R_exact_1pct.notna().sum(),
                    reproduced_within_2pct=d.R_exact_2pct.notna().sum(),
                    median_R_low=d.R_low.median(),
                    median_R_low_synchronous=d.R_low_synchronous.median(),
                    median_R_exact_1pct=d.R_exact_1pct.median(),
                    q25=d.R_exact_1pct.quantile(0.25),
                    q75=d.R_exact_1pct.quantile(0.75),
                    median_ratio_log=(np.log(d.R_exact_1pct) / np.log(d.R_low_synchronous)).median(),
                )
            ),
            include_groups=False,
        )
        .reset_index()
    )
    s.to_csv(DATA / "exact_summary.csv", index=False, float_format="%.5g")
    print(s.round(4).T.to_string())
