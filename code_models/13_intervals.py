"""95 % intervals for the headline rates by resampling donors, and the same rates by layer. Kinetics are the ten recorded conductances throughout,
so the intervals describe variation between animals and not between synapse samples (for those see leave_one_conductance_out.csv).
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
a, b = C10.a, C10.b
rng = np.random.default_rng(97)
long = []
rec = np.load(CACHE / "recorded.npz")["Y"].astype(float)
par = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
for lab, name in (("slow", "0.06, 0.20, 0.34"), ("fast", "0.20, 0.40, 0.60")):
    S = Sensor(*C10.TRIPLES[name], DT)
    for j, path in enumerate(("basal", "apical")):
        r = C10.test(S, rec[:, j, 0][:, a], rec[:, j, 1][:, b])
        q = C10.test(S, par[:, j, 0], par[:, j, 1])
        for what, lim in zip(("above recorded limit", "above mixture limit"), limits(name)):
            long += [
                (f"no noise, recorded kinetics, {what}", lab, path, IDS[i], 100 * above(r[i], lim).mean())
                for i in range(206)
                if np.isfinite(r[i]).all()
            ] + [
                (f"no noise, same kinetics, {what}", lab, path, IDS[i], 100.0 * above(q[i], lim))
                for i in range(206)
                if np.isfinite(q[i])
            ]
p = DATA / "recorded_in_noise_by_cell.csv"
if p.exists():
    t = pd.read_csv(p)
    long += [
        (
            f"bound-based test, {c.source}, {c.conductance}, {c.pairs} pairs",
            c.rates,
            c.path,
            c.cell,
            c.recorded_5pct,
        )
        for c in t.itertuples()
    ]
d = pd.DataFrame(long, columns="result rates path cell value".split())
d["donor"] = d.cell.map(dict(zip(IDS, DONOR)))
d["layer"] = d.cell.map(dict(zip(IDS, LAYER)))
rows = []
for key, g in d.groupby(["result", "rates", "path"], sort=False):
    s = g.groupby("donor").value.agg(["sum", "size"]).to_numpy(float)
    k = rng.integers(0, len(s), (4000, len(s)))
    m = s[k, 0].sum(1) / s[k, 1].sum(1)
    rows.append((*key, len(g), len(s), g.value.mean(), *np.quantile(m, [0.025, 0.975])))
r = pd.DataFrame(rows, columns="result rates path cells donors mean low95 high95".split())
r.to_csv(DATA / "intervals.csv", index=False, float_format="%.4g")
print(r.round(1).to_string())
l = (
    d[d.result.str.startswith("no noise, recorded kinetics, above recorded")]
    .groupby(["rates", "path", "layer"])
    .value.agg(["size", "mean"])
    .unstack(["rates", "path"])
    .round(1)
)
print(l.to_string())
d[d.result.str.startswith("no noise")].groupby(["result", "rates", "path", "layer"]).value.agg(
    cells="size", mean="mean"
).reset_index().to_csv(DATA / "by_layer.csv", index=False, float_format="%.4g")
