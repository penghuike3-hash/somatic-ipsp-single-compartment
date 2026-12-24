"""How different must the two conductances be, if only their decay or only their rise differs, for one passive compartment
to give the contrast found in the tree? Peaks are matched to the tree's two peaks; the leak is the cell's own (and 0.5x, 2x).
"""

from importlib import import_module
import cells as C
from cells import *

N6 = import_module("06_noise")
full = C.bank.copy()
DEC = np.r_[1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0]
RISE = np.r_[1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def wave(d=1.0, r=1.0):
    C.bank = full.assign(d1=full.d1 * d, d2=full.d2 * d, r=full.r * r)
    w = template()
    C.bank = full
    return w


def fitted(w, target, k):
    amp = np.full(206, 0.05)
    for _ in range(12):
        amp = amp * np.clip(target / N6.compartment(amp[:, None] * w, k).max(1), 0.2, 5)
    return N6.compartment(amp[:, None] * w, k)


Y = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
peak = Y[..., :].max(-1)
rows, by = [], []
for j, path in enumerate(("basal", "apical")):
    ok = np.isfinite(peak[:, j]).all(1)
    pk = np.where(ok[:, None], peak[:, j], 1.0)
    tree = r_low(scores(Y[:, j, 0], Y[:, j, 1]))
    for scale in (0.5, 1.0, 2.0):
        k = Z["k"] * scale
        near = fitted(wave(), pk[:, 0], k)
        for what, grid in (("decay", DEC), ("rise", RISE)):
            R = np.array(
                [
                    r_low(scores(near, fitted(wave(**{"d" if what == "decay" else "r": x}), pk[:, 1], k)))
                    for x in grid
                ]
            ).T
            top = np.maximum.accumulate(R, 1)
            need = np.array(
                [np.interp(tree[i], top[i], grid) if tree[i] <= top[i, -1] else np.inf for i in range(206)]
            )
            need = np.where(tree <= 1 + 1e-9, 1.0, need)
            v = need[ok]
            for x, r in zip(grid, np.nanmedian(R[ok], 0)):
                rows.append((path, scale, what, x, r))
            by += [(IDS[i], path, scale, what, tree[i], need[i], R[i].max()) for i in np.flatnonzero(ok)]
b = pd.DataFrame(
    by, columns="cell path leak_scale changed R_low_tree ratio_needed largest_R_low_in_grid".split()
)
b.to_csv(DATA / "ratio_needed_by_cell.csv", index=False, float_format="%.6g")
pd.DataFrame(rows, columns="path leak_scale changed ratio median_R_low".split()).to_csv(
    DATA / "ratio_curve.csv", index=False, float_format="%.6g"
)
q = (
    b.groupby(["path", "leak_scale", "changed"])
    .ratio_needed.agg(
        cells="size",
        q10=lambda v: np.quantile(v, 0.1, method="lower"),
        q25=lambda v: np.quantile(v, 0.25, method="lower"),
        median=lambda v: np.quantile(v, 0.5, method="lower"),
        q75=lambda v: np.quantile(v, 0.75, method="higher"),
        above_1p5=lambda v: (v > 1.5).sum(),
        above_2=lambda v: (v > 2).sum(),
        not_reached=lambda v: np.isinf(v).sum(),
    )
    .reset_index()
)
q.to_csv(DATA / "ratio_needed.csv", index=False, float_format="%.5g")
print(q.round(3).to_string())
print(
    pd.DataFrame(rows, columns="path leak_scale changed ratio median_R_low".split())
    .query("leak_scale == 1")
    .pivot_table(index=["changed", "ratio"], columns="path", values="median_R_low")
    .round(4)
    .to_string()
)
