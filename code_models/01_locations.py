"""Tolerance as a function of where the contacts sit. Four random contacts per group, four draws per distance bin,
mean pulse, -70 mV. Groups are paired within a cell: perisomatic (<= 40 um) against every bin, and draws within a bin
against each other (no systematic distance difference: a negative control).
Optional argument: factor on the conductance, e.g. 0.1 for the linear limit (cable filtering without local saturation).
"""

from cells import *

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
TAG = "" if SCALE == 1 else f"_x{SCALE:g}"
g = SCALE * template()


def job(i):
    m = model(i)
    v0, _ = hold(m, -70.0)
    Y = np.full((len(BINS), DRAWS, N), np.nan)
    d = np.full((len(BINS), DRAWS), np.nan)
    for b, (_, kinds, lo, hi) in enumerate(BINS):
        for r in range(DRAWS):
            s = random_group(m, kinds, lo, hi, np.random.default_rng([515, int(IDS[i]), b, r]))
            if s is not None:
                Y[b, r] = respond(m, s, g, v0, -75.0)
                d[b, r] = m["dist"][s].mean()
    return Y, d


out = everyone(job)
Y = np.array([o[0] for o in out])
d = np.array([o[1] for o in out])
np.savez(CACHE / f"locations{TAG}.npz", Y=Y.astype("float32"), distance=d, ids=IDS)
rows = []


def add(kind, i, a, b, P, D, dp, dd):
    s = scores(P, D)
    r = r_low(s)
    f = free_excluded(s)
    for k in range(len(P)):
        if np.isfinite(P[k]).all() and np.isfinite(D[k]).all():
            rows.append(
                (
                    kind,
                    IDS[i],
                    LAYER[i],
                    a,
                    b,
                    dp[k],
                    dd[k],
                    r[k],
                    *[r_low(s[k], W) for W in (0, 1, 3, 4, 5)],
                    bool(f[k]),
                    half_width(P[k]),
                    half_width(D[k]),
                    rise_time(P[k]),
                    rise_time(D[k]),
                    P[k].max(),
                    D[k].max(),
                )
            )


name = [f"{b[0]} {b[2]}-{b[3]}" for b in BINS]
for i in range(206):
    for b in range(1, len(BINS)):  # perisomatic against each bin, draw by draw
        add("perisomatic vs bin", i, name[0], name[b], Y[i, 0], Y[i, b], d[i, 0], d[i, b])
    for b in range(len(BINS)):  # same bin, both orders
        for r, q in ((0, 1), (1, 0), (2, 3), (3, 2)):
            add("same bin", i, name[b], name[b], Y[i, b, [r]], Y[i, b, [q]], d[i, b, [r]], d[i, b, [q]])
t = pd.DataFrame(
    rows,
    columns="comparison cell layer first second dist_first_um dist_second_um R_low R_low_W0 R_low_W1 R_low_W3 "
    "R_low_W4 R_low_W5 excluded_free width_first_ms width_second_ms rise_first_ms rise_second_ms peak_first_mV peak_second_mV".split(),
)
t.to_csv(DATA / f"locations_by_pair{TAG}.csv", index=False, float_format="%.6g")


def summary(d):
    return pd.Series(
        dict(
            cells=d.cell.nunique(),
            pairs=len(d),
            distance_um=d.dist_second_um.median(),
            median_R_low=d.R_low.median(),
            q25=d.R_low.quantile(0.25),
            q75=d.R_low.quantile(0.75),
            excluded_R1=100 * (d.R_low > 1 + 1e-9).mean(),
            excluded_R1_01=100 * (d.R_low > 1.01).mean(),
            excluded_R1_02=100 * (d.R_low > 1.02).mean(),
            excluded_free=100 * d.excluded_free.mean(),
            wider=100 * (d.width_second_ms > d.width_first_ms).mean(),
            slower_rise=100 * (d.rise_second_ms > d.rise_first_ms).mean(),
            peak_mV=d.peak_second_mV.median(),
        )
    )


t["layer_group"] = np.where(t.layer == "VISp5", "layer 5", "other layers")
s = pd.concat(
    [
        t.groupby(["comparison", "second"], sort=False)
        .apply(summary, include_groups=False)
        .reset_index()
        .assign(layer_group="all"),
        t.groupby(["comparison", "second", "layer_group"], sort=False)
        .apply(summary, include_groups=False)
        .reset_index(),
    ]
)
s.to_csv(DATA / f"locations_summary{TAG}.csv", index=False, float_format="%.5g")
print(s[s.layer_group == "all"].round(4).to_string())
