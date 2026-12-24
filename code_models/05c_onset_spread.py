"""Median tolerance against the onset spread allowed within a region (standard setting, slow rates, 0.125 ms bins)."""

from cells import *

Y = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
rows = []
for j, path in enumerate(("basal", "apical")):
    s = scores(Y[:, j, 0], Y[:, j, 1])
    s = s[np.isfinite(s).all(1)]
    for W in np.arange(0, 8.01, 0.5):
        r = r_low(s, W)
        rows.append(
            (path, W, len(r), np.median(r), *np.quantile(r, [0.25, 0.75]), (r > 1.01).sum(), (r > 1.02).sum())
        )
t = pd.DataFrame(
    rows, columns="path onset_spread_ms cells median q25 q75 excluded_R1_01 excluded_R1_02".split()
)
t.to_csv(DATA / "onset_spread.csv", index=False, float_format="%.6g")
print(t.round(4).to_string())
