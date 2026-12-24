"""Frequency triples compared by what they detect. Simulated averages from 06c_shared.py (recorded kinetics, onsets within 2 ms,
cutoffs passed by 5 % of the single compartments of the same cell). The triple is chosen on training donors, scored on the others.
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
N6 = import_module("06_noise")
C6 = import_module("06c_shared")
K, NB, REP = 10, 200, 8
a, b = C6.a, C6.b
TR = [(s0, f) for s0 in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6) for f in (0.5, 0.7, 0.8)]
SS = [Sensor(round(s * (1 - f), 4), round(f * s, 4), 0.5) for s, f in TR]


f = np.load(CACHE / "shape_rules.npz")
T, C = (f[k].astype(float).reshape(206, 2, 2, K, NB, 4).mean(-1) for k in "TC")
rows, held = [], []
donors = np.unique(DONOR)
for j, path in enumerate(("basal", "apical")):
    for n in (200, 800, np.inf):

        def one(i):
            if not np.isfinite(T[i, j]).all():
                return np.full((2, len(TR)), np.nan)
            rng = np.random.default_rng([58, i, j, 0 if np.isinf(n) else int(n)])
            x, t = (C6.contrasts(*C6.averages(int(IDS[i]), y[i, j], n, rng, REP), SS) for y in (C, T))
            cut = np.quantile(x, 0.95, axis=0, method="higher")
            return (x > cut + 1e-9).mean(0), (t > cut + 1e-9).mean(0)

        r = np.array(everyone(one))
        m = np.nanmean(r, 0) * 100
        rows += [(path, n, *TR[c], m[0, c], m[1, c]) for c in range(len(TR))]
        for rep in range(20):
            order = np.random.default_rng(rep).permutation(donors)
            for fold in range(5):
                te = np.isin(DONOR, order[fold::5])
                c = np.nanmean(r[~te, 1], 0).argmax()
                held.append(
                    (
                        path,
                        n,
                        *TR[c],
                        100 * np.nanmean(r[te, 1, c]),
                        100 * np.nanmean(r[te, 1, TR.index((0.2, 0.7))]),
                    )
                )
t = pd.DataFrame(rows, columns="path pairs s0 h_over_s0 compartment_pct tree_pct".split())
t.to_csv(DATA / "frequency_detection.csv", index=False, float_format="%.5g")
h = pd.DataFrame(held, columns="path pairs s0 h_over_s0 heldout_pct heldout_manuscript_pct".split())
h.to_csv(DATA / "frequency_detection_heldout.csv", index=False, float_format="%.5g")
print(
    t.pivot_table(index=["s0", "h_over_s0"], columns=["path", "pairs"], values="tree_pct", sort=False)
    .round(1)
    .to_string()
)
print(h.groupby(["path", "pairs"])[["heldout_pct", "heldout_manuscript_pct"]].mean().round(1).to_string())
print(h.groupby(["path", "pairs", "s0", "h_over_s0"]).size().to_string())
