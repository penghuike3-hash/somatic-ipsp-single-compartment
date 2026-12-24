"""Control for the cutoff rules in noise. With proximal and distal labels exchanged the true contrast of the tree is negative and its
'distal' response rises faster, so whatever still passes the cutoff does so because the tree's statistic is noisier, not because of the site.
Cutoff per cell: passed by 5 % of the single compartments treated in the same way. Every n-th cell (argument, default 1).
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
C6 = import_module("06c_shared")
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
I = np.arange(STEP // 2, 206, STEP)
K, NB, REP = 10, 200, 8
SS = [Sensor(0.06, 0.14, 0.5), Sensor(0.2, 0.2, 0.5)]
RULES = ("contrast, slow rates", "contrast, fast rates", "rise 20-80 %")
rows = []


def stats(cell, y, n, seed):
    P, D = C6.averages(cell, y, n, np.random.default_rng(seed), REP)
    r = np.nan_to_num(np.log(C6.shape(D) / C6.shape(P)), nan=-np.inf)
    return np.column_stack([C6.contrasts(P, D, SS), r[:, 2]])


for tag, cond in (("", "x1"), ("_x4", "x4")):
    f = np.load(CACHE / f"shape_rules{tag}.npz")
    T, C = (f[k].astype(float).reshape(206, 2, 2, K, NB, 4).mean(-1) for k in "TC")
    for j, path in enumerate(("basal", "apical")):
        for n in (200, 800, np.inf):
            for swap in (False, True):

                def one(i):
                    if not np.isfinite(T[i, j]).all():
                        return None
                    o = slice(None, None, -1) if swap else slice(None)
                    m = 0 if np.isinf(n) else int(n)
                    x, t = (stats(int(IDS[i]), Y[i, j][o], n, [71, i, j, m, q]) for q, Y in enumerate((C, T)))
                    return (t > np.quantile(x, 0.95, axis=0, method="higher") + 1e-9).mean(0)

                v = 100 * np.mean([r for r in everyone(one, I) if r is not None], 0)
                rows += [
                    (path, cond, n, q, "exchanged" if swap else "true order", x) for q, x in zip(RULES, v)
                ]
t = pd.DataFrame(rows, columns="path conductance pairs rule labels tree_pct".split())
t.to_csv(
    DATA / ("swap_control.csv" if STEP == 1 else "swap_control_pilot.csv"), index=False, float_format="%.4g"
)
print(
    t.pivot_table(
        index=["path", "conductance", "rule"], columns=["labels", "pairs"], values="tree_pct", sort=False
    )
    .round(1)
    .to_string()
)
