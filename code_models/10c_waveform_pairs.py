"""Which pairs of published waveforms pass the 5 % limit in one compartment, and what is left when none may pass.

The 5 % limit of 10_triples.py is an average over the 90 ordered pairs of different waveforms and both paths. This script counts, for each pair,
the cells in which one compartment and the tree pass it. It also raises the limit to the largest value that any pair reaches in
one compartment of any cell (library limit). Output: waveform_pairs.csv (one row per pair), waveform_pairs_summary.csv
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
a, b, K = C10.a, C10.b, C10.K
rec = np.load(CACHE / "recorded.npz")["Y"].astype(float)
rows, summary, data = [], [], []
for j in (0, 1):
    ok = np.isfinite(rec[:, j]).all((1, 2, 3))
    X = np.where(ok[:, None, None, None], rec[:, j], 1e-3)
    data.append((np.stack([C10.fitted(X[:, r].max(-1)) for r in (0, 1)], 1)[ok], X[ok]))
for name in ("0.06, 0.20, 0.34", "0.20, 0.40, 0.60"):
    S = Sensor(*C10.TRIPLES[name], DT)
    limit, mixture = limits(name)
    one, trees = ([C10.test(S, v[k][:, 0][:, a], v[k][:, 1][:, b]) for v in data] for k in (0, 1))
    top = max(np.nanmax(x) for x in one)
    for path, x, t in zip(("basal", "apical"), one, trees):
        false, tree = above(x, limit).mean(0), above(t, limit).mean(0)
        rows += [
            (name, path, bank.key[p], bank.key[d], 100 * f, 100 * h) for p, d, f, h in zip(a, b, false, tree)
        ]
        never = false == 0
        summary.append(
            (name, path, len(x), limit, (false == 1).sum(), ((false > 0) & (false < 1)).sum(), never.sum())
            + (100 * false.mean(), 100 * tree.mean(), 100 * tree[never].mean())
            + (top, 100 * above(t, top).mean(), mixture, 100 * above(t, mixture).mean())
        )
pd.DataFrame(rows, columns="rates path proximal distal compartment_pct tree_pct".split()).to_csv(
    DATA / "waveform_pairs.csv", index=False, float_format="%.6g"
)
s = pd.DataFrame(
    summary,
    columns="rates path cells R_at_5pct pairs_in_all_cells pairs_in_some_cells pairs_in_no_cell compartment_pct tree_pct "
    "tree_pct_other_pairs library_limit tree_pct_library mixture_limit tree_pct_mixture".split(),
)
s.to_csv(DATA / "waveform_pairs_summary.csv", index=False, float_format="%.10g")
print(s.round(3).T.to_string())
