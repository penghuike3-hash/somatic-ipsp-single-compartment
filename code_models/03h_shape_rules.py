"""Three rules on the same pairs of recorded conductances, for the tree and for one passive compartment with matched peaks.
Every contact has its own onset, uniform within 2 ms, in both. Rules: distal/proximal half-width, distal/proximal 10-90 % rise time,
both together (linear discriminant trained on other donors), and the transform contrast. No noise.
Optional argument: conductance factor."""

from importlib import import_module
from cells import *

N6 = import_module("06_noise")
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1][0].isdigit() else 1.0
TAG = "" if SCALE == 1 else f"_x{SCALE:g}"
G = SCALE * template(which=slice(None))
K = 10
a, b = np.array([(a, b) for a in range(K) for b in range(K) if a != b]).T


def onsets(i, j):
    return np.random.default_rng([733, i, j]).integers(0, round(2 / DT) + 1, (2, K, 4))


def shifted(g, d):
    return np.stack([np.r_[np.zeros(x), g[: N - x]] for x in d], 1)


def job(i):
    m = model(i)
    v0, _ = hold(m, -70.0)
    T = np.full((2, 2, K, N), np.nan)
    C = T.copy()
    for j, kind in enumerate((3, 4)):
        path = longest_path(m, kind)
        if path is None:
            continue
        o = onsets(i, j)
        for r, s in enumerate((path[0][:4], path[0][5:])):
            for q in range(K):
                w = shifted(G[q], o[r, q])
                T[j, r, q] = respond(m, s, w, v0, -75.0)
            w = np.array([shifted(G[q], o[r, q]).mean(1) for q in range(K)])
            amp = np.full(K, 0.05)
            k = np.full(K, Z["k"][i])
            top = T[j, r].max(-1)
            for _ in range(12):
                amp = amp * np.clip(top / N6.compartment(amp[:, None] * w, k).max(1), 0.2, 5)
            C[j, r] = N6.compartment(amp[:, None] * w, k)
    return T, C


def width(y):
    k = y.argmax()
    h = np.flatnonzero(y >= y[k] / 2)
    return half_width(y) if h[-1] + 1 < N else np.inf


def lda(X, y, group):
    out = np.empty(len(y))
    X = np.clip(X, -3, 3)
    folds = np.random.default_rng(5).permutation(np.unique(group))
    for f in range(5):
        te = np.isin(group, folds[f::5])
        A, B = X[~te & (y == 1)], X[~te & (y == 0)]
        w = np.linalg.solve(np.cov(A.T) + np.cov(B.T), A.mean(0) - B.mean(0))
        out[te] = X[te] @ w
    return out


if __name__ == "__main__":
    F = CACHE / f"shape_rules{TAG}.npz"
    if not F.exists():
        r = everyone(job)
        np.savez(F, T=np.array([x[0] for x in r], "float32"), C=np.array([x[1] for x in r], "float32"))
    f = np.load(F)
    V = {"tree": f["T"].astype(float), "one compartment": f["C"].astype(float)}
    rows, curves = [], []
    for j, path in enumerate(("basal", "apical")):
        ok = np.flatnonzero(np.isfinite(V["tree"][:, j]).all((1, 2, 3)))
        val = {}
        for name, Y in V.items():
            Y = Y[ok, j]
            hw, rt = (np.array([[[h(y) for y in q] for q in c] for c in Y]) for h in (width, rise_time))
            with np.errstate(all="ignore"):
                val[name] = dict(
                    wide=np.nan_to_num(
                        np.log(hw[:, 1][:, b] / hw[:, 0][:, a]), nan=0.0, posinf=9.0, neginf=-9.0
                    ).ravel(),
                    rise=np.log(rt[:, 1][:, b] / rt[:, 0][:, a]).ravel(),
                    contrast=np.concatenate(
                        [np.nan_to_num(r_low(scores(y[0][a], y[1][b])), nan=1.0) for y in Y]
                    ),
                )
            print(path, name, "half-width beyond the window:", int(np.isinf(hw).sum()), "of", hw.size)
        X = np.concatenate(
            [np.stack([val[n]["wide"], val[n]["rise"]], 1) for n in ("one compartment", "tree")]
        )
        y = np.repeat([0, 1], len(X) // 2)
        g = np.tile(np.repeat(DONOR[ok], len(a)), 2)
        z = lda(X, y, g)
        val["one compartment"]["both"], val["tree"]["both"] = z[y == 0], z[y == 1]
        for rule, label in (
            ("wide", "distal response wider"),
            ("rise", "distal response rises more slowly"),
            ("both", "both, linear discriminant"),
            ("contrast", "transform contrast, onsets within 2 ms"),
        ):
            x, t = val["one compartment"][rule], val["tree"][rule]
            order = np.sort(x)
            lo, hi = np.searchsorted(order, t, "left"), np.searchsorted(order, t, "right")
            auc = (lo + hi).mean() / 2 / len(x)
            q = [np.quantile(x, 1 - l, method="higher") for l in (0.05, 0.1)]
            e = 1e-6
            rows.append(
                (
                    path,
                    label,
                    auc,
                    q[0] if rule in ("both", "contrast") else np.exp(q[0]),
                    *[100 * (x > c + e).mean() for c in q],
                    *[100 * (t > c + e).mean() for c in q],
                )
            )
            for l in np.r_[0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]:
                c = np.quantile(x, 1 - l, method="higher")
                curves.append((path, label, 100 * (x > c + e).mean(), 100 * (t > c + e).mean()))
    r = pd.DataFrame(
        rows,
        columns="path rule auc cutoff_5pct compartment_pct_at_5 compartment_pct_at_10 tree_pct_at_5 tree_pct_at_10".split(),
    )
    r.to_csv(DATA / f"shape_rules{TAG}.csv", index=False, float_format="%.5g")
    pd.DataFrame(curves, columns="path rule compartment_pct tree_pct".split()).to_csv(
        DATA / f"shape_rules_curve{TAG}.csv", index=False, float_format="%.5g"
    )
    print(r.round(3).to_string())
