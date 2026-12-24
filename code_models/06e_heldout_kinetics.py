"""Can the triple and the cutoffs be set on some synapses and used on others? The ten conductances are split 5/5 (20 splits).
Triple and cutoff (5 % of single compartments, one value for all cells of a pair count) come from pairs of the first five.
They are applied to pairs of the other five, in donors that were not used. The rise-time rule is treated in the same way. Optional argument 4: four times the conductance.
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C6 = import_module("06c_shared")
K, NB, REP = 10, 200, 8
a, b = C6.a, C6.b
TR = [(s0, f) for s0 in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6) for f in (0.5, 0.7)]
SS = [Sensor(round(s * (1 - f), 4), round(f * s, 4), 0.5) for s, f in TR]
NAMES = [*TR, "rise 20-80 %", "rise 10-90 %"]
M = len(TR)
TAG = f"_x{sys.argv[1]}" if len(sys.argv) > 1 else ""
f = np.load(CACHE / f"shape_rules{TAG}.npz")
T, C = (f[k].astype(float).reshape(206, 2, 2, K, NB, 4).mean(-1) for k in "TC")
rows = []
donors = np.unique(DONOR)
A, B = np.tile(a, REP), np.tile(b, REP)


def stats(cell, y, n, rng):
    P, D = C6.averages(cell, y, n, rng, REP)
    r = np.nan_to_num(np.log(C6.shape(D) / C6.shape(P)), nan=-np.inf)
    return np.column_stack([C6.contrasts(P, D, SS), r[:, 2], r[:, 1]]).astype("float32")


for n in (50, 200, 800, np.inf):
    V = []
    for j in (0, 1):

        def one(i):
            if not np.isfinite(T[i, j]).all():
                return np.full((2, 90 * REP, M + 2), np.nan, "float32")
            rng = np.random.default_rng([59, i, j, 0 if np.isinf(n) else int(n)])
            return np.stack([stats(int(IDS[i]), y[i, j], n, rng) for y in (C, T)])

        V.append(np.array(everyone(one)))
    V = np.array(V)  # path, cell, source, experiment, statistic
    for split in range(20):
        g = np.random.default_rng([3, split])
        p = g.permutation(K)
        first = np.isin(A, p[:5]) & np.isin(B, p[:5])
        second = np.isin(A, p[5:]) & np.isin(B, p[5:])
        train = np.isin(DONOR, g.permutation(donors)[::2])
        for j, path in enumerate(("basal", "apical")):
            x = V[j][:, 0][:, first][train]
            x = x[np.isfinite(V[j][train, 1, 0, -2]) | (V[j][train, 1, 0, -2] == -np.inf)].reshape(-1, M + 2)
            cut = np.quantile(x, 0.95, axis=0, method="higher")
            u = np.nanmean(
                np.where(
                    np.isnan(V[j][train][:, 1][:, first]), np.nan, V[j][train][:, 1][:, first] > cut + 1e-6
                ),
                (0, 1),
            )
            best = int(u[:M].argmax())
            rate = [
                np.nanmean(
                    np.where(
                        np.isnan(V[j][~train][:, q][:, second]),
                        np.nan,
                        V[j][~train][:, q][:, second] > cut + 1e-6,
                    ),
                    (0, 1),
                )
                for q in (0, 1)
            ]
            for name, c in (
                ("chosen triple", best),
                ("manuscript triple", TR.index((0.2, 0.7))),
                ("0.2, 0.4, 0.6 per ms", TR.index((0.4, 0.5))),
                ("rise 20-80 %", M),
                ("rise 10-90 %", M + 1),
            ):
                rows.append((path, n, split, name, str(NAMES[c]), 100 * rate[0][c], 100 * rate[1][c]))
t = pd.DataFrame(rows, columns="path pairs split rule selected compartment_pct tree_pct".split())
t.to_csv(DATA / f"heldout_kinetics_by_split{TAG}.csv", index=False, float_format="%.5g")
s = (
    t.groupby(["path", "rule", "pairs"], sort=False)
    .agg(
        compartment_pct=("compartment_pct", "mean"),
        compartment_sd=("compartment_pct", "std"),
        tree_pct=("tree_pct", "mean"),
        tree_sd=("tree_pct", "std"),
    )
    .reset_index()
)
s.to_csv(DATA / f"heldout_kinetics{TAG}.csv", index=False, float_format="%.5g")
print(
    s.pivot_table(index=["path", "rule"], columns="pairs", values=["compartment_pct", "tree_pct"], sort=False)
    .round(1)
    .to_string()
)
print(t[t.rule == "chosen triple"].groupby(["path", "pairs", "selected"]).size().to_string())
