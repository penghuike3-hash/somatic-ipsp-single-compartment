"""Slower distal rise. The distal conductance is passed through an exponential filter (0-4 ms), as slower gating or spread-out
release would do. One compartment, matched peaks, onsets within 2 ms allowed. When does each triple exclude it wrongly?
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
N6 = C10.N6
K, a, b, G = C10.K, C10.a, C10.b, C10.G
TAU = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
rows = []
g = template()


def slow(w, tau):
    """Bin averages of the conductance filtered by exp(-t/tau)/tau, peak restored."""
    if tau == 0:
        return w
    y = np.zeros(w.shape[:-1])
    out = np.empty_like(w)
    p = -np.expm1(-DT / tau)
    for j in range(N):
        out[..., j] = w[..., j] + (y - w[..., j]) * p * tau / DT
        y = y + (w[..., j] - y) * p
    return out / out.max(-1, keepdims=True) * w.max(-1, keepdims=True)


peak = 0.5
k = Z["k"]


def fit(w, k, target):
    amp = np.full(len(w), 0.05)
    for _ in range(12):
        amp = amp * np.clip(target / N6.compartment(amp[:, None] * w, k).max(1), 0.2, 5)
    return N6.compartment(amp[:, None] * w, k)


same = lambda w: fit(np.tile(w, (206, 1)), k, peak)
near = same(g)
allp = lambda W: fit(np.tile(W, (206, 1)), np.repeat(k, K), peak).reshape(206, K, N)
P = allp(G)
for tau in TAU:
    d = same(slow(g, tau))
    D = allp(slow(G, tau))
    for name, (lo, h) in C10.TRIPLES.items():
        S = Sensor(lo, h, DT)
        R5, free = limits(name)
        r = C10.test(S, near, d)
        q = C10.test(S, P[:, a], D[:, b])
        rows.append(
            (
                name,
                tau,
                np.median(r),
                100 * above(r, R5).mean(),
                100 * above(q, R5).mean(),
                100 * above(q, free).mean(),
            )
        )
t = pd.DataFrame(
    rows,
    columns="rates distal_filter_ms median_R_low_same_kinetics excluded_pct_same_kinetics excluded_pct_recorded_kinetics above_free_limit_pct".split(),
)
t.to_csv(DATA / "rise.csv", index=False, float_format="%.6g")
print(
    t.pivot_table(
        index="distal_filter_ms",
        columns="rates",
        values=["median_R_low_same_kinetics", "excluded_pct_recorded_kinetics", "above_free_limit_pct"],
        sort=False,
    )
    .round(4)
    .to_string()
)
# the filter that would give a single compartment the tolerance of each neuron
par = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
fine = np.r_[0, np.arange(0.5, 12.1, 0.5)]
out = []
for name in ("0.06, 0.20, 0.34", "0.20, 0.40, 0.60"):
    S = Sensor(*C10.TRIPLES[name], DT)
    curve = np.maximum.accumulate([np.median(C10.test(S, near, same(slow(g, x)))) for x in fine])
    for j, path in enumerate(("basal", "apical")):
        ok = np.isfinite(par[:, j]).all((1, 2))
        r = C10.test(S, par[ok, j, 0], par[ok, j, 1])
        need = np.where(r > 1 + 1e-9, np.where(r <= curve[-1], np.interp(r, curve, fine), np.inf), np.nan)
        v = np.nan_to_num(need, nan=0.0)
        out.append(
            (name, path, ok.sum(), *np.quantile(v, [0.25, 0.5, 0.75], method="lower"), np.isinf(v).sum())
        )
o = pd.DataFrame(
    out, columns="rates path cells filter_q25_ms filter_median_ms filter_q75_ms beyond_12ms".split()
)
o.to_csv(DATA / "rise_needed.csv", index=False, float_format="%.5g")
print(o.round(3).to_string())
for dt in (0.125, 0.5):
    S = Sensor(0.2, 0.2, dt)
    M = Sensor(0.06, 0.14, dt)
    print(
        dt,
        "sampling allowance at peaks 0.2/0.5/1/2 mV",
        [float(np.round(S.cost(np.array([[x, x]]))[0], 4)) for x in (0.2, 0.5, 1.0, 2.0)],
        "manuscript triple",
        [float(np.round(M.cost(np.array([[x, x]]))[0], 4)) for x in (0.2, 0.5, 1.0, 2.0)],
    )
