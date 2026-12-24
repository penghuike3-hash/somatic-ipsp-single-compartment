"""The bound-based test in noise when proximal and distal inputs take different ones of the ten recorded conductances (onsets within 2 ms).
One experiment for each of the 90 ordered pairs, cell and setting, for the tree and for one compartment with matched peaks. Allowed spread:
the value that single compartments exceed in 5 % of the pairs without noise. Critical value: largest of noise_calibration_*.csv.
Optional argument: use every n-th cell (pilot)."""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
N6 = import_module("06_noise")
STEP = int(sys.argv[1]) if len(sys.argv) > 1 else 1
I = np.arange(STEP // 2, 206, STEP)
C = [pd.read_csv(p).critical.max() for p in sorted(DATA.glob("noise_calibration_*.csv"))]
crit = max(C) if len(C) == 2 else 2.8
print("critical value", crit, C)
a, b = np.array([(a, b) for a in range(10) for b in range(10) if a != b]).T
rows = []
for tag, cond in (("", "x1"), ("_x4", "x4")):
    f = np.load(CACHE / f"shape_rules{tag}.npz")
    V = {"tree": f["T"], "one compartment": f["C"]}
    for name, (lo, h) in {"slow": (0.06, 0.14), "fast": (0.2, 0.2)}.items():
        R5, free = limits(rate_name(lo, h))
        N6.S = Sensor(lo, h, DT)
        N6.FREE1 = 2 * np.log(free)
        lim = [1.01, R5, "free"]
        for j, path in enumerate(("basal", "apical")):
            for n in (64, 200, 800):
                for src, Y in V.items():

                    def one(i):
                        if not np.isfinite(V["tree"][i, j]).all():
                            return None
                        m = np.stack([Y[i, j, 0][a], Y[i, j, 1][b]], 1).astype(float)
                        return (
                            N6.values(int(IDS[i]), m, n, "resampled", lim, [61, i, n, j], n=90) > crit
                        ).mean(0)

                    rows += [
                        (IDS[i], path, cond, name, n, src, *(100 * r))
                        for i, r in zip(I, N6.many(one, I))
                        if r is not None
                    ]
t = pd.DataFrame(
    rows, columns="cell path conductance rates pairs source R1_01 recorded_5pct mixture_limit".split()
)
out = "" if STEP == 1 else "_pilot"
t.to_csv(DATA / f"recorded_in_noise_by_cell{out}.csv", index=False, float_format="%.4g")
s = (
    t.groupby(["path", "conductance", "rates", "pairs", "source"], sort=False)[
        ["R1_01", "recorded_5pct", "mixture_limit"]
    ]
    .mean()
    .reset_index()
)
s.to_csv(DATA / f"recorded_in_noise{out}.csv", index=False, float_format="%.4g")
print(
    s.pivot_table(
        index=["path", "conductance", "rates"],
        columns=["source", "pairs"],
        values="recorded_5pct",
        sort=False,
    )
    .round(1)
    .to_string()
)
print(
    s.pivot_table(
        index=["path", "conductance", "rates"],
        columns=["source", "pairs"],
        values="mixture_limit",
        sort=False,
    )
    .round(1)
    .to_string()
)
