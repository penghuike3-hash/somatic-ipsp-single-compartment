"""Kinetic differences of the size found between recorded synapses. Proximal and distal inputs take any two of the ten fitted
conductances. The same pairs are given to one passive compartment (cell's leak, matched peaks) and to the tree.
For each allowed spread R: how often is the compartment excluded wrongly, and how often the tree."""

from importlib import import_module
from cells import *

N6 = import_module("06_noise")
G = template(which=slice(None))
K = len(G)
PAIR = [(a, b) for a in range(K) for b in range(K) if a != b]
a, b = np.array(PAIR).T


def job(i):
    m = model(i)
    v0, _ = hold(m, -70.0)
    Y = np.full((2, 2, K, N), np.nan)
    for j, kind in enumerate((3, 4)):
        path = longest_path(m, kind)
        if path is not None:
            Y[j] = [[respond(m, s, g, v0, -75.0) for g in G] for s in (path[0][:4], path[0][5:])]
    return Y


Y = np.array(everyone(job))
np.savez(CACHE / "recorded.npz", Y=Y.astype("float32"))
by = []


def fitted(target):
    amp = np.full((206, K), 0.05)
    k = np.repeat(Z["k"], K)
    w = np.tile(G, (206, 1))
    for _ in range(12):
        y = N6.compartment(amp.reshape(-1, 1) * w, k).reshape(206, K, N)
        amp = amp * np.clip(target / y.max(-1), 0.2, 5)
    return N6.compartment(amp.reshape(-1, 1) * w, k).reshape(206, K, N)


for j, path in enumerate(("basal", "apical")):
    ok = np.isfinite(Y[:, j]).all((1, 2, 3))
    X = np.where(ok[:, None, None, None], Y[:, j], 1e-3)
    C1 = np.stack([fitted(X[:, r].max(-1)) for r in (0, 1)], 1)
    for name, V in (("tree", X), ("one compartment", C1)):
        for i in np.flatnonzero(ok):
            s = scores(V[i, 0][a], V[i, 1][b])
            v = r_low(s)
            good = np.isfinite(s).all(1)
            v = np.where(good, v, np.nan)
            f = np.where(good, free_excluded(s), False)
            by += [(IDS[i], DONOR[i], path, name, x, y, z, w) for x, y, z, w in zip(a, b, v, f)]
t = pd.DataFrame(by, columns="cell donor path source proximal distal R_low free".split())
t.to_csv(CACHE / "recorded_by_pair.csv", index=False, float_format="%.6g")
rows = []
for (path, source), d in t.groupby(["path", "source"], sort=False):
    for R in (1.0, 1.005, 1.01, 1.015, 1.02, 1.03, 1.05):
        rows.append(
            (
                path,
                source,
                R,
                len(d),
                100 * (d.R_low > R + 1e-9).mean(),
                100 * (d.R_low > R + 1e-9).groupby(d.cell).mean().median(),
            )
        )
r = pd.DataFrame(rows, columns="path source allowed_R cases excluded_pct median_cell_pct".split())
r.to_csv(DATA / "recorded_kinetics.csv", index=False, float_format="%.5g")
print(
    r.pivot_table(index=["path", "allowed_R"], columns="source", values="excluded_pct", sort=False)
    .round(2)
    .to_string()
)
c = t[t.source == "one compartment"].groupby(["proximal", "distal"]).R_low.max()
print("largest R_low in one compartment over cells and pairs", c.max())
print(c.sort_values(ascending=False).head(8).round(4).to_string())
q = t.groupby(["path", "source"]).R_low.quantile([0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).unstack().round(4)
print(q.to_string())
q.to_csv(DATA / "recorded_quantiles.csv")
i, j = np.triu_indices(K, 1)
s = SENS[0].s
edge = np.arange(N + 1) * DT
F = np.array([[(g * (np.exp(-x * edge[:-1]) - np.exp(-x * edge[1:])) / x).sum() for x in s] for g in G])
q = np.log(F[i] / F[j])
print(
    "transform spread between recorded conductances: median, max",
    np.exp(np.ptp(q, axis=1)).size,
    np.median(np.exp(np.ptp(q, axis=1))).round(3),
    np.exp(np.ptp(q, axis=1)).max().round(3),
)
pd.DataFrame(dict(first=i, second=j, transform_spread=np.exp(np.ptp(q, axis=1)))).to_csv(
    DATA / "recorded_spreads.csv", index=False, float_format="%.5g"
)
