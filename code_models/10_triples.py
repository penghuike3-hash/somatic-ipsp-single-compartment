"""The main noiseless results with the slow rates (0.06, 0.20, 0.34 per ms) and with faster ones, from the stored traces.
A spread R means different things at different rates, so triples are compared at the spread that a single compartment exceeds in
5 % of the pairs of recorded conductances ('recorded kinetics'). This 5 % limit is one number per set of rates, taken over the
cells, both paths and all 90 pairs together, and saved in triples.csv. The other scripts read it with cells.limits. Allowances: onsets within 2 ms, truncation, sampling at 0.125 ms.
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
N6 = import_module("06_noise")
K = 10
a, b = np.array([(a, b) for a in range(K) for b in range(K) if a != b]).T
G = template(which=slice(None))
TRIPLES = {
    "0.06, 0.20, 0.34": (0.06, 0.14),
    "0.10, 0.30, 0.50": (0.1, 0.2),
    "0.20, 0.40, 0.60": (0.2, 0.2),
    "0.25, 0.50, 0.75": (0.25, 0.25),
}


def test(S, P, D, W=2.0):
    P, D = np.broadcast_arrays(P, D)
    sh = P.shape[:-1]
    X = np.stack([P, D], -2).reshape(-1, 2, N)
    out = np.full(len(X), np.nan)
    ok = np.isfinite(X).all((1, 2)) & (X.max((1, 2)) < 4.9)
    for c in np.array_split(np.flatnonzero(ok), max(1, ok.sum() // 4000)):
        try:
            out[c] = clean(X[c], S)
        except AssertionError:
            for i in c:
                try:
                    out[i] = clean(X[i : i + 1], S)[0]
                except AssertionError:
                    pass
    h = S.s[1] - S.s[0]
    return np.exp(np.maximum(out + 2 * np.log(np.cosh(h)) - 2 * np.log(np.cosh(h * W / 2)), 0) / 2).reshape(
        sh
    )


def fitted(target):
    amp = np.full((206, K), 0.05)
    k = np.repeat(Z["k"], K)
    w = np.tile(G, (206, 1))
    for _ in range(12):
        y = N6.compartment(amp.reshape(-1, 1) * w, k).reshape(206, K, N)
        amp = amp * np.clip(target / y.max(-1), 0.2, 5)
    return N6.compartment(amp.reshape(-1, 1) * w, k).reshape(206, K, N)


if __name__ == "__main__":
    rec = np.load(CACHE / "recorded.npz")["Y"].astype(float)
    par = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
    loc = np.load(CACHE / "locations.npz")
    print({k: loc[k].shape for k in loc.files})
    LY = loc["Y"]
    rows, dist, on = [], [], []
    one = {}
    for j in (0, 1):
        ok = np.isfinite(rec[:, j]).all((1, 2, 3))
        Y = np.where(ok[:, None, None, None], rec[:, j], 1e-3)
        one[j] = (ok, np.stack([fitted(Y[:, r].max(-1)) for r in (0, 1)], 1))
    for name, (lo, h) in TRIPLES.items():
        S = Sensor(lo, h, DT)
        X = [test(S, C[ok, 0][:, a], C[ok, 1][:, b]) for ok, C in (one[0], one[1])]  # one compartment
        R5 = five_percent_limit(np.concatenate([x.ravel() for x in X]))
        free = np.exp(mixture_limit(S.s) / 2)
        print(name, "onset allowance", S.J, "5 % limit", R5, "mixture limit", free, flush=True)
        for j, path in enumerate(("basal", "apical")):
            ok, x = one[j][0], X[j]
            t = test(S, rec[ok, j, 0][:, a], rec[ok, j, 1][:, b])
            m = test(S, par[ok, j, 0], par[ok, j, 1])
            rows.append(
                (
                    name,
                    path,
                    ok.sum(),
                    R5,
                    100 * above(x, R5).mean(),
                    100 * above(t, R5).mean(),
                    np.nanmedian(m),
                    *np.nanquantile(m, [0.25, 0.75]),
                    above(m, R5).sum(),
                    above(m, free).sum(),
                    free,
                    np.isnan(m).sum(),
                )
            )
            for W in (0, 1, 2, 3, 4, 5, 6):
                w = test(S, par[ok, j, 0], par[ok, j, 1], W)
                on.append((name, path, W, np.nanmedian(w), above(w, R5).sum()))
        P = LY[:, :1]
        for c in range(1, LY.shape[1]):
            r = test(S, P[:, 0], LY[:, c])
            r = r.reshape(-1)
            dist.append(
                (
                    name,
                    c,
                    np.isfinite(r).sum(),
                    np.nanmedian(r),
                    *np.nanquantile(r, [0.25, 0.75]),
                    100 * above(r[np.isfinite(r)], R5).mean(),
                )
            )
    r = pd.DataFrame(
        rows,
        columns="rates path cells R_at_5pct compartment_pct tree_pct_recorded_kinetics median_R_low_same_kinetics q25 q75 above_R_at_5pct above_free free_limit unusable".split(),
    )
    r.to_csv(DATA / "triples.csv", index=False, float_format="%.10g")
    print(r.round(4).to_string())
    o = pd.DataFrame(on, columns="rates path onset_spread_ms median_R_low above_R_at_5pct".split())
    o.to_csv(DATA / "triples_onset.csv", index=False, float_format="%.6g")
    print(
        o.pivot_table(
            index=["rates", "path"], columns="onset_spread_ms", values="above_R_at_5pct", sort=False
        ).to_string()
    )
    q = pd.DataFrame(dist, columns="rates bin cases median_R_low q25 q75 above_R_at_5pct".split())
    q.to_csv(DATA / "triples_distance.csv", index=False, float_format="%.6g")
    print(
        q.pivot_table(index="bin", columns="rates", values="above_R_at_5pct", sort=False).round(1).to_string()
    )
