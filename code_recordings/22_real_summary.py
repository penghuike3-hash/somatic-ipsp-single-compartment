"""Uncertainty of the real spread, and how well each measure tells SST-PV pairs from pairs of one class on the same cell. python 22_real_summary.py OUT"""

from synphys import *

OUT = Path(sys.argv[1])
Y = pd.read_csv(OUT / "synapses.csv")
r = pd.read_csv(OUT / "repeatability.csv")
r = r[r.check.str.startswith("same")].set_index("rates")
INFL = r.robust_sd_of_z.clip(lower=1.0)
g = np.random.default_rng(11)
rows = []


def boot(W, f, B=4000):
    k, n = pd.factorize(W.post)[0], W.post.nunique()
    idx = [np.flatnonzero(k == i) for i in range(n)]
    out = []
    for _ in range(B):
        out.append(f(W.iloc[np.concatenate([idx[i] for i in g.integers(0, n, n)])]))
    return np.nanquantile(out, [0.025, 0.975])


for lab in RATES:
    W = pairs(Y, 0.1 * INFL[lab], lab)
    same = W[W.pair.isin(["pvalb-pvalb", "sst-sst"])]
    true = lambda w: np.sqrt(max((w[f"d_{lab}"] ** 2 - w[f"se_{lab}"] ** 2).mean(), 0))
    lo, hi = boot(same, true)
    m = true(same)
    rows.append(
        (
            lab,
            len(same),
            same.post.nunique(),
            same[f"d_{lab}"].std(ddof=0),
            m,
            lo,
            hi,
            np.exp(1.645 * m / 2),
            np.exp(1.645 * hi / 2),
        )
    )
s = pd.DataFrame(
    rows,
    columns="rates same_class_pairs cells sd_with_error true_sd low95 high95 R_95pct R_95pct_upper".split(),
)
s.to_csv(OUT / "real_spread.csv", index=False, float_format="%.5g")
print(s.round(4).to_string())
W = pairs(Y, 0.1 * INFL["fast"], "fast")
same = W[W.pair.isin(["pvalb-pvalb", "sst-sst"])].copy()
diff = W[W.pair == "pvalb-sst"].copy()
rows = []


def auc(w, v):
    a, b = w[w.kind == 0][v].dropna().to_numpy(), w[w.kind == 1][v].dropna().to_numpy()
    a = np.r_[a, -a]
    return np.nan if not len(a) or not len(b) else ((b[:, None] > a).mean() + 0.5 * (b[:, None] == a).mean())


A = pd.concat([same.assign(kind=0), diff.assign(kind=1)], ignore_index=True)
for v, name in (
    ("d_slow", "contrast, 0.06 0.20 0.34 per ms"),
    ("d_middle", "contrast, 0.1 0.3 0.5 per ms"),
    ("d_fast", "contrast, 0.2 0.4 0.6 per ms"),
    ("d_log_rise", "20-80 % rise time"),
    ("d_log_width", "half-width"),
):
    q = A.dropna(subset=[v])
    lo, hi = boot(q, lambda w: auc(w, v))
    a = q[q.kind == 0][v]
    cut = np.quantile(np.abs(a), 0.9)
    b = q[q.kind == 1][v]
    rows.append(
        (
            name,
            (q.kind == 1).sum(),
            (q.kind == 0).sum(),
            b.median(),
            a.std(ddof=0),
            auc(q, v),
            lo,
            hi,
            100 * (b > cut).mean(),
        )
    )
t = pd.DataFrame(
    rows,
    columns="measure sst_pv_pairs same_class_pairs median_sst_minus_pv sd_same_class auc low95 high95 sst_pv_above_5pct_cutoff".split(),
)
t.to_csv(OUT / "real_auc.csv", index=False, float_format="%.4g")
print(t.round(3).to_string())
k = Y[Y.se_fast < 0.1 * INFL.fast]
print(
    k[k.pre_cre.isin(["pvalb", "sst"])]
    .groupby("pre_cre")[["peak", "rise", "width", "sweeps", "se_fast", "se_slow"]]
    .median()
    .round(3)
    .to_string()
)
print(diff.groupby(["post_class", "post_cre"]).post.nunique().to_string())
q = A.dropna(subset=["d_fast", "d_log_rise"])
lo, hi = boot(q, lambda w: auc(w, "d_log_rise") - auc(w, "d_fast"))
d = pd.DataFrame(
    [("rise time minus fast contrast", auc(q, "d_log_rise") - auc(q, "d_fast"), lo, hi)],
    columns="comparison auc_difference low95 high95".split(),
)
d.to_csv(OUT / "real_auc_difference.csv", index=False, float_format="%.4g")
print(d.round(3).to_string())
