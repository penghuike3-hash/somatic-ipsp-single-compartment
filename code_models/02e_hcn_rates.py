"""Does the HCN current hide the site from fast rates as well? The scan of 02c_hcn.py, scored with each frequency triple at the
spread that a single compartment exceeds in 5 % of the recorded pairs. Layer 5 cells, whole tree held at -80 or -70 mV.
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
g = template()
FACT = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
VOLT = (-80.0, -70.0)
I = np.flatnonzero(LAYER == "VISp5")


def job(i):
    Y = np.full((len(FACT), len(VOLT), 2, 2, N), np.nan)
    base = model(i)
    ap, bas = longest_path(base, 4), longest_path(base, 3)[0]
    for a, f in enumerate(FACT):
        m = dict(base, hv=np.ascontiguousarray(base["hv"] * f))
        for b, V in enumerate(VOLT):
            v0, _ = hold(m, V, "uniform")
            E = -64.0 if V < -75 else -75.0
            for j, s in enumerate((bas, None if ap is None else ap[0])):
                if s is not None:
                    Y[a, b, j] = [respond(m, x, g, v0, E) * 5 / abs(E - V) for x in (s[:4], s[5:])]
    return Y


Y = np.array(everyone(job, I))
np.savez(CACHE / "hcn.npz", Y=Y.astype("float32"), cells=IDS[I])
rows = []
for name, (lo, h) in C10.TRIPLES.items():
    S = Sensor(lo, h, DT)
    R5, free = limits(name)
    for j, path in enumerate(("basal", "apical")):
        for b, V in enumerate(VOLT):
            for a, f in enumerate(FACT):
                y = Y[:, a, b, j]
                r = C10.test(S, y[:, 0], y[:, 1])
                ok = np.isfinite(r)
                rows.append(
                    (
                        name,
                        path,
                        V,
                        f,
                        ok.sum(),
                        np.nanmedian(r),
                        100 * above(r[ok], R5).mean(),
                        100 * above(r[ok], free).mean(),
                    )
                )
t = pd.DataFrame(
    rows,
    columns="rates path voltage_mV HCN_factor usable median_R_low above_R_at_5pct above_free_limit".split(),
)
t.to_csv(DATA / "hcn_rates.csv", index=False, float_format="%.6g")
print(
    t.pivot_table(
        index=["path", "voltage_mV", "HCN_factor"],
        columns="rates",
        values=["above_R_at_5pct", "above_free_limit"],
        sort=False,
    )
    .round(1)
    .to_string()
)
