"""Layer 5 cells with the whole tree held at the potential, or with a constant current at the soma alone, which leaves the distal
dendrite near rest. Average waveform at the longest paths, 5 % limits of 10_triples.py. Output: soma_hold.csv
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
g = template()
HOLD = [(mode, V) for mode in ("uniform", "soma") for V in (-80.0, -70.0)]


def job(i):
    m = model(i)
    ap, bas = longest_path(m, 4), longest_path(m, 3)[0]
    if ap is None:
        return None
    Y = np.empty((len(HOLD), 2, 2, N))
    farthest = np.empty(len(HOLD))
    for h, (mode, V) in enumerate(HOLD):
        v0, _ = hold(m, V, mode)
        farthest[h] = v0.max() - 70
        E = -64.0 if V < -75 else -75.0
        for j, s in enumerate((bas, ap[0])):
            Y[h, j] = [respond(m, x, g, v0, E) * 5 / abs(E - V) for x in (s[:4], s[5:])]
    return Y, farthest


out = [o for o in everyone(job, np.flatnonzero(LAYER == "VISp5")) if o is not None]
Y = np.array([o[0] for o in out])
top = np.array([o[1] for o in out])
rows = []
for name in ("0.06, 0.20, 0.34", "0.20, 0.40, 0.60"):
    S = Sensor(*C10.TRIPLES[name], DT)
    R5 = limits(name)[0]
    for h, (mode, V) in enumerate(HOLD):
        for j, path in enumerate(("basal", "apical")):
            r = C10.test(S, Y[:, h, j, 0], Y[:, h, j, 1])
            rows.append(
                (name, mode, V, path, np.isfinite(r).sum(), np.nanmedian(r))
                + (100 * above(r, R5).mean(), top[:, h].mean())
            )
t = pd.DataFrame(
    rows,
    columns="rates held voltage_mV path cells median_R_low above_R_at_5pct mean_highest_potential_mV".split(),
)
t.to_csv(DATA / "soma_hold.csv", index=False, float_format="%.6g")
print(t.round(3).to_string())
