"""Error in the assumed driving force. The responses have a true value of 5 mV and are analysed with other values."""

from cells import *

Y = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
rows = []
sys.path.insert(0, str(HERE))
limit = None
for q in (2.5, 3.5, 4.0, 5.0, 6.0, 7.5, 10.0, 15.0):
    for j, path in enumerate(("basal", "apical")):
        s = scores(Y[:, j, 0], Y[:, j, 1], q)
        ok = np.isfinite(s).all(1)
        r = r_low(s[ok])
        rows.append((path + " input", q, ok.sum(), np.median(r), (r > 1.01).sum(), (r > 1.02).sum()))
from importlib import import_module

N6 = import_module("06_noise")
g = template()
P0 = Y[:, 0].max(-1)
shift = lambda d: np.r_[np.zeros(round(d / DT)), g[: N - round(d / DT)]] if d else g
for delay in (0, 4):
    out = []
    for w, target in zip((g, shift(delay) + np.exp(0.4) * shift(delay + 2)), P0.T):
        amp = np.full(206, 0.05)
        for _ in range(9):
            amp = amp * np.clip(target / N6.compartment(amp[:, None] * w, Z["k"]).max(1), 0.2, 5)
        out.append(N6.compartment(amp[:, None] * w, Z["k"]))
    for q in (2.5, 3.5, 4.0, 5.0, 6.0, 7.5, 10.0, 15.0):
        s = scores(out[0], out[1], q)
        ok = np.isfinite(s).all(1)
        r = r_low(s[ok])
        rows.append(
            (
                f"single compartment at the limit, delay {delay} ms",
                q,
                ok.sum(),
                np.median(r),
                (r > 1.01).sum(),
                (r > 1.02).sum(),
            )
        )
        rows[-1] = rows[-1] + ((r > 1 + 1e-9).sum(),)
rows = [r if len(r) == 7 else r + (np.nan,) for r in rows]
t = pd.DataFrame(
    rows,
    columns="response assumed_driving_force_mV usable median_R_low excluded_R1_01 excluded_R1_02 excluded_R1".split(),
)
t.to_csv(DATA / "driving_force.csv", index=False, float_format="%.5g")
print(t.round(4).to_string())
