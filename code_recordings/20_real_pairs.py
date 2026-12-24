"""PV and SST inputs on the same cell. python 20_real_pairs.py DATABASE OUT MODEL_TABLES (folder with triples.csv)"""

from synphys import *

OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
A, R = load(sys.argv[1])
K = noise_model(A)
Y, T = table(A, K)
Y.to_csv(OUT / "synapses.csv", index=False, float_format="%.6g")
rob = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
rows = []
# 1 repeatability
for lab in RATES:
    q = T.pivot_table(index="syn", columns="holding", values=[f"C_{lab}", f"se_{lab}"]).dropna()
    d = (q[f"C_{lab}"][-55.0] - q[f"C_{lab}"][-70.0]).to_numpy()
    e = np.hypot(q[f"se_{lab}"][-55.0], q[f"se_{lab}"][-70.0]).to_numpy()
    k = e < 0.2
    rows.append(
        (
            "same synapse, -55 minus -70 mV",
            lab,
            k.sum(),
            np.median(d[k]),
            rob(d[k]),
            np.median(e[k]),
            rob((d / e)[k]),
            np.corrcoef(q[f"C_{lab}"][-55.0][k], q[f"C_{lab}"][-70.0][k])[0, 1],
        )
    )
    F = R.copy()
    F["C"], F["se"] = np.array(
        [contrast(r.y, r.t0, r.tau, RATES[lab], K, "flat", end=min(18.0, r.win)) for r in F.itertuples()]
    ).T
    j = F[["syn", "C", "se"]].merge(Y[["syn", f"C_{lab}", f"se_{lab}"]], on="syn").dropna()
    k = (j.se < 0.15) & (j[f"se_{lab}"] < 0.15)
    d = (j[f"C_{lab}"] - j.C)[k].to_numpy()
    rows.append(
        (
            "all pulses minus first pulses (sweeps shared)",
            lab,
            k.sum(),
            np.median(d),
            rob(d),
            np.median(np.hypot(j.se, j[f"se_{lab}"])[k]),
            np.nan,
            np.corrcoef(j.C[k], j[f"C_{lab}"][k])[0, 1],
        )
    )
r = pd.DataFrame(
    rows, columns="check rates synapses median robust_sd median_se robust_sd_of_z correlation".split()
)
r.to_csv(OUT / "repeatability.csv", index=False, float_format="%.4g")
print(r.round(3).to_string())
INFL = {l: max(1.0, r[(r.rates == l) & r.check.str.startswith("same")].robust_sd_of_z.iloc[0]) for l in RATES}
print("errors are multiplied by", {k: round(v, 2) for k, v in INFL.items()}, "from here on")
for l in RATES:
    Y[f"se_{l}"] *= INFL[l]
Y.to_csv(OUT / "synapses.csv", index=False, float_format="%.6g")
LIM = {l: 0.1 * INFL[l] for l in RATES}


def cells(Y, lab, limit, a="pvalb", b="sst", value=None, tau2=0.0):
    """One difference per postsynaptic cell: mean of class b minus mean of class a, with its variance."""
    g = Y[(Y[f"se_{lab}"] < limit) & Y.pre_cre.isin([a, b])]
    out = []
    for post, h in g.groupby("post"):
        p, q = h[h.pre_cre == a], h[h.pre_cre == b]
        if len(p) and len(q):
            f = (
                (lambda t: t[f"C_{lab}"].to_numpy())
                if value is None
                else (lambda t: np.log(t[value].to_numpy()))
            )
            e = f"se_{lab}"
            out.append(
                (
                    post,
                    h.ex.iloc[0],
                    h.post_class.iloc[0],
                    h.post_cre.iloc[0],
                    f(q).mean() - f(p).mean(),
                    (p[e] ** 2).sum() / len(p) ** 2
                    + (q[e] ** 2).sum() / len(q) ** 2
                    + tau2 * (1 / len(p) + 1 / len(q)),
                    len(p),
                    len(q),
                )
            )
    return pd.DataFrame(out, columns="post ex post_class post_cre d var n_pv n_sst".split())


def test(c, seed=1, B=20000, weighted=True):
    """Weighted mean, interval from resampling experiments, and two-sided p value from all sign changes of whole experiments."""
    d, w, ex = c.d.to_numpy(), 1 / c["var"].to_numpy() if weighted else np.ones(len(c)), pd.factorize(c.ex)[0]
    k = ex.max() + 1
    sw, sd = np.bincount(ex, w, k), np.bincount(ex, w * d, k)
    m = sd.sum() / sw.sum()
    g = np.random.default_rng(seed)
    i = g.integers(0, k, (B, k))
    b = sd[i].sum(1) / sw[i].sum(1)
    f = np.c_[(np.arange(2 ** (k - 1))[:, None] >> np.arange(k - 1) & 1) * 2 - 1, np.ones(2 ** (k - 1))]
    p = (np.abs(f @ sd) >= abs(sd.sum()) - 1e-12).mean()
    return m, *np.quantile(b, [0.025, 0.975]), p, len(c), k


# 2 spread between inputs of the same class, beyond the measurement error; same cell against different cells
rows = []
for lab in RATES:
    W = pairs(Y, LIM[lab], lab)
    for name in ("pvalb-pvalb", "sst-sst"):
        w = W[W.pair == name]
        d, e = w[f"d_{lab}"].to_numpy(), w[f"se_{lab}"].to_numpy()
        ex = max((d**2 - e**2).mean(), 0)
        cls = Y[(Y.pre_cre == name.split("-")[0]) & (Y[f"se_{lab}"] < LIM[lab])]
        v, u, pc = cls[f"C_{lab}"].to_numpy(), cls[f"se_{lab}"].to_numpy(), cls.post_class.to_numpy()
        g = np.random.default_rng(3)
        post, expt = cls.post.to_numpy(), cls.ex.to_numpy()
        i, j = np.triu_indices(len(v), 1)
        same = (pc[i] == pc[j]) & (post[i] != post[j])
        near = same & (expt[i] == expt[j])
        D, E2 = v[i] - v[j], u[i] ** 2 + u[j] ** 2
        sd = lambda k: np.sqrt(max((D[k] ** 2 - E2[k]).mean(), 0)) if k.any() else np.nan
        one = post[i] == post[j]
        obs = (D[one] ** 2 - E2[one]).mean()
        null = []  # cells exchanged between synapses of one class and one kind of target
        for _ in range(4000):
            q = np.arange(len(v))
            for c in np.unique(pc):
                k = np.flatnonzero(pc == c)
                q[k] = g.permutation(k)
            a_, b_ = q[i[one]], q[j[one]]
            null.append(((v[a_] - v[b_]) ** 2 - u[a_] ** 2 - u[b_] ** 2).mean())
        rows.append(
            (
                lab,
                name,
                len(d),
                w.post.nunique(),
                d.std(ddof=0),
                np.sqrt((e**2).mean()),
                np.sqrt(ex),
                np.quantile(np.abs(d), 0.9),
                near.sum(),
                sd(near),
                sd(same),
                (np.sum(np.array(null) <= obs) + 1) / 4001,
            )
        )
s = pd.DataFrame(
    rows,
    columns="rates pair pairs cells sd_same_cell error_sd true_sd_same_cell q90_same_cell pairs_other_cell_same_slice true_sd_other_cell_same_slice true_sd_other_cells p_same_cell_smaller".split(),
)
s.to_csv(OUT / "same_class_spread.csv", index=False, float_format="%.4g")
print(s.round(3).to_string())


# 3 SST minus PV on the same cell
def scaled(y, lab):
    return y.assign(**{f"se_{lab}": y[f"se_{lab}"] * INFL[lab]})


rows = []
main = None
for lab in RATES:
    tau2 = s[(s.rates == lab) & (s.pair == "pvalb-pvalb")].true_sd_same_cell.iloc[0] ** 2 / 2
    for limit in (0.05, 0.1, 0.2):
        c = cells(Y, lab, limit * INFL[lab], tau2=tau2)
        main = c if (lab, limit) == ("fast", 0.1) else main
        for grp, h in [("all", c)] + list(c.groupby("post_class")):
            if h.ex.nunique() >= 3:
                rows.append((lab, limit, "constant plus tail", grp, *test(h), (h.d > 0).sum()))
for lab in ("slow", "fast"):
    tau2 = s[(s.rates == lab) & (s.pair == "pvalb-pvalb")].true_sd_same_cell.iloc[0] ** 2 / 2
    for name, kw in (
        ("flat baseline", dict(baseline="flat")),
        ("window to 12 ms", dict(end=12.0)),
        ("window to 15 ms", dict(end=15.0)),
        ("window from 0.5 ms", dict(start=0.5)),
    ):
        c = cells(scaled(table(A, K, {lab: RATES[lab]}, **kw)[0], lab), lab, LIM[lab], tau2=tau2)
        rows.append((lab, 0.1, name, "all", *test(c), (c.d > 0).sum()))
    for h in (-55.0, -70.0):
        c = cells(scaled(table(A[A.holding == h], K, {lab: RATES[lab]})[0], lab), lab, LIM[lab], tau2=tau2)
        if c.ex.nunique() >= 3:
            rows.append((lab, 0.1, f"only {h:g} mV", "all", *test(c), (c.d > 0).sum()))
for v in ("rise", "width"):
    Z = Y[np.isfinite(Y[v])]
    c = cells(Z, "fast", LIM["fast"], value=v, tau2=0.0)
    rows.append((f"ln {v}", 0.1, "unweighted", "all", *test(c, weighted=False), (c.d > 0).sum()))
t = pd.DataFrame(
    rows,
    columns="measure se_limit analysis post_class difference low95 high95 p cells experiments positive".split(),
)
t.to_csv(OUT / "sst_minus_pv.csv", index=False, float_format="%.4g")
print(t.round(4).to_string())
main.to_csv(OUT / "sst_minus_pv_by_cell.csv", index=False, float_format="%.5g")
W = pairs(Y, LIM["fast"])
W.to_csv(OUT / "same_cell_pairs.csv", index=False, float_format="%.5g")
print(W.groupby("pair").size().to_string())

# 4 single pairs that exclude one compartment: contrast above onset allowance (2 ms) + kinetic allowance + 1.645 standard errors
rows = []
Z5 = model_limits(sys.argv[3])
for lab in RATES:
    W = pairs(Y, LIM[lab], lab)
    h = RATES[lab][1] - RATES[lab][0]
    J = 2 * np.log(np.cosh(h))
    for name, w in W.groupby("pair"):
        if name in ("pvalb-pvalb", "sst-sst", "pvalb-sst"):
            for what, R_ in (
                ("identical kinetics", 1.0),
                ("spread of ten published conductances", Z5[lab][0]),
                ("any mixture of them", Z5[lab][1]),
            ):
                x = J + 2 * np.log(R_) + 1.645 * w[f"se_{lab}"]
                rows.append(
                    (
                        lab,
                        name,
                        what,
                        J + 2 * np.log(R_),
                        len(w),
                        w.post.nunique(),
                        (w[f"d_{lab}"] > x).sum(),
                        (-w[f"d_{lab}"] > x).sum(),
                    )
                )
e = pd.DataFrame(
    rows,
    columns="rates pair allowed limit pairs cells second_input_more_distal first_input_more_distal".split(),
)
e.to_csv(OUT / "pairs_excluding_one_compartment.csv", index=False, float_format="%.5g")
print(e.round(3).to_string())
