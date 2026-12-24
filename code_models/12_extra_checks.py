"""Three checks. No noise; limits are the spreads that a passive compartment exceeds in 5 % of recorded pairs.
1 One site in an active neuron: both inputs at the soma of the full tree, with its HCN and M currents, any two recorded conductances.
2 Unequal strength: distal conductance 0.1 or 4 times the standard one, proximal unchanged, and the reverse (stored location runs).
3 Weight of single conductances: limits and detection again without each of the ten conductances."""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
G, K, a, b = C10.G, C10.K, C10.a, C10.b
S = {n: Sensor(*C10.TRIPLES[n], DT) for n in ("0.06, 0.20, 0.34", "0.20, 0.40, 0.60")}
LIM = {n: limits(n) for n in S}  # 5 % limit, mixture limit
rows = []


def soma(i):
    m = model(i)
    out = []
    for V, mode in ((-70.0, "uniform"), (-80.0, "uniform"), (-60.0, "uniform")):
        v0, _ = hold(m, V, mode)
        E = -75.0 if V > -72 else -64.0
        out.append([[respond(m, [0] * 4, k * g, v0, E) * 5 / abs(E - V) for g in G] for k in (0.25, 1.0)])
    return np.array(out)


Y = np.array(everyone(soma))
for v, V in enumerate((-70, -80, -60)):
    for name, s in S.items():
        for lab, p, d in (
            ("equal strength", 1, 1),
            ("distal four times weaker", 1, 0),
            ("distal four times stronger", 0, 1),
        ):
            r = C10.test(s, Y[:, v, p][:, a], Y[:, v, d][:, b])
            rows.append(
                (
                    "one site, active neuron",
                    name,
                    f"{V} mV, {lab}",
                    r.size,
                    np.isfinite(r).mean() * 100,
                    100 * above(r, LIM[name][0]).mean(),
                    100 * above(r, LIM[name][1]).mean(),
                )
            )
L = {
    k: np.load(CACHE / f"locations{t}.npz")["Y"].astype(float)
    for k, t in ((1, ""), (0.1, "_x0.1"), (4, "_x4"))
}
groups = {"basal > 160 um": [4, 5], "apical 200-400 um": [8, 9], "apical > 400 um": [10, 11, 12]}
for name, s in S.items():
    for p, d in ((1, 1), (1, 0.1), (1, 4), (0.1, 1), (4, 1)):
        r = C10.test(s, L[p][:, :1], L[d])
        c = C10.test(
            s, np.stack([L[p][:, :, 0], L[p][:, :, 2]], 2), np.stack([L[d][:, :, 1], L[d][:, :, 3]], 2)
        )
        for g, k in groups.items():
            q = r[:, k]
            rows.append(
                (
                    g,
                    name,
                    f"proximal x{p:g}, distal x{d:g}",
                    np.isfinite(q).sum(),
                    100.0,
                    100 * above(q[np.isfinite(q)], LIM[name][0]).mean(),
                    100 * above(q[np.isfinite(q)], LIM[name][1]).mean(),
                )
            )
        q = c[np.isfinite(c)]
        rows.append(
            (
                "same distance",
                name,
                f"first x{p:g}, second x{d:g}",
                q.size,
                100.0,
                100 * above(q, LIM[name][0]).mean(),
                100 * above(q, LIM[name][1]).mean(),
            )
        )
t = pd.DataFrame(
    rows,
    columns="comparison rates setting cases usable_pct above_recorded_limit_pct above_mixture_limit_pct".split(),
)
t.to_csv(DATA / "extra_checks.csv", index=False, float_format="%.5g")
print(t.round(2).to_string())
rec = np.load(CACHE / "recorded.npz")["Y"].astype(float)
jk, data = [], []
for j in (0, 1):
    ok = np.isfinite(rec[:, j]).all((1, 2, 3))
    X = np.where(ok[:, None, None, None], rec[:, j], 1e-3)
    data.append((X[ok], np.stack([C10.fitted(X[:, r].max(-1)) for r in (0, 1)], 1)[ok]))
for name, s in S.items():
    x, y = ([C10.test(s, v[k][:, 0][:, a], v[k][:, 1][:, b]) for v in data] for k in (1, 0))
    for out in (-1, *range(K)):
        k = (a != out) & (b != out)
        R = five_percent_limit(np.concatenate([v[:, k].ravel() for v in x]))
        assert out >= 0 or abs(R - LIM[name][0]) < 1e-8
        jk += [(p, name, out, R, 100 * above(v[:, k], R).mean()) for p, v in zip(("basal", "apical"), y)]
j = pd.DataFrame(jk, columns="path rates conductance_left_out limit tree_pct".split())
j.to_csv(DATA / "leave_one_conductance_out.csv", index=False, float_format="%.6g")
print(
    j[j.conductance_left_out >= 0]
    .groupby(["path", "rates"])
    .agg(
        limit_min=("limit", "min"),
        limit_max=("limit", "max"),
        tree_min=("tree_pct", "min"),
        tree_max=("tree_pct", "max"),
    )
    .round(4)
    .to_string()
)
