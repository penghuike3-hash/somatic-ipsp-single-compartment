"""Cable prediction of the contrast in the linear limit (conductance x 0.1).

On a uniform cable the somatic transform of an input at electrotonic distance L is attenuated by exp(-L sqrt(1 + s tau)).
The contrast between two sites is then   D = (L_D - L_P) [ 2 sqrt(1 + s0 tau) - sqrt(1 + s_- tau) - sqrt(1 + s_+ tau) ],
which is positive and proportional to distance, and the largest tolerated spread is exp(D/2) before allowances.
L is summed along the path with the local diameter and the resting membrane conductance, tau = c / g at rest.
"""

from cells import *

f = np.load(CACHE / "locations_x0.1.npz")
Y = f["Y"].astype(float)
S = SENS[0]
s = S.s


def contrast(P, D):
    F = lambda y: (-5 * np.log1p(-y / 5)) @ S.W[0].T + 0.08 * (y / (1 - y / 5)) @ S.w.T / s
    return np.log(F(D) / F(P)) @ np.array([1, -2, 1.0])


def job(i):
    m = model(i)
    fit = FIT.iloc[i]
    par, d = m["p"], m["dist"]
    n = m["n"]
    seg = np.r_[0.0, d[1:] - d[par[1:]]]
    h0, m0 = 1 / (1 + 0.193 * np.exp(-70 / 33.1) / (0.00643 * 84.9 / np.expm1(84.9 / 11.9))), 1 / (
        1 + np.exp(-2 * 0.1 * (-70 + 35))
    )
    # membrane rate (1/ms) and specific conductance (mS/cm2 for 1 uF/cm2 of shaft, doubled for spines)
    rate = fit.leak / fit.cm + m["hv"] * h0 + m["mv"] * m0
    g_spec = rate * fit.cm * 2 * 1e-3  # S/cm2
    r2 = np.r_[1.0, m["a"][1:] * 100.0 * seg[1:] / (1e5 * np.pi)]
    diam = 2 * np.sqrt(r2) * 1e-4  # cm
    lam = np.sqrt(diam / 4 / (g_spec * 100.0)) * 1e4
    dL = seg / lam
    L = np.zeros(n)
    W = np.zeros(n)  # um
    for j in range(1, n):
        L[j] = L[par[j]] + dL[j]
        W[j] = W[par[j]] + dL[j] * np.sqrt(1 / rate[j])
    q = lambda x, tau: x * (2 * np.sqrt(1 + s[1] * tau) - np.sqrt(1 + s[0] * tau) - np.sqrt(1 + s[2] * tau))
    tau = 1 / rate
    C = np.zeros(n)
    for j in range(1, n):
        C[j] = C[par[j]] + q(dL[j], tau[j])
    ans = []
    site = {}
    for b, (_, kinds, lo, hi) in enumerate(BINS):
        for r in range(DRAWS):
            x = random_group(m, kinds, lo, hi, np.random.default_rng([515, int(IDS[i]), b, r]))
            if x is not None:
                site[b, r] = x
    for b in range(1, len(BINS)):
        for r in range(DRAWS):
            if (b, r) in site:
                P, D = site[0, r], site[b, r]
                ans.append(
                    (
                        IDS[i],
                        LAYER[i],
                        f"{BINS[b][0]} {BINS[b][2]}-{BINS[b][3]}",
                        d[D].mean() - d[P].mean(),
                        L[D].mean() - L[P].mean(),
                        C[D].mean() - C[P].mean(),
                        contrast(Y[i, 0, r], Y[i, b, r]),
                    )
                )
    return ans


t = pd.DataFrame(
    sum(everyone(job), []),
    columns="cell layer bin distance_um electrotonic_distance contrast_cable contrast_tree".split(),
)
t.to_csv(DATA / "cable_by_pair.csv", index=False, float_format="%.6g")
t["type"] = t.bin.str.split().str[0]
rows = []
for name, d in [("all", t)] + list(t.groupby("type")):
    rows.append(
        (
            name,
            len(d),
            d.contrast_tree.corr(d.contrast_cable),
            d.contrast_tree.corr(d.contrast_cable, method="spearman"),
            (d.contrast_tree / d.contrast_cable).median(),
            np.polyfit(d.contrast_cable, d.contrast_tree, 1)[0],
            d.contrast_tree.corr(d.distance_um, method="spearman"),
            d.contrast_tree.corr(d.electrotonic_distance, method="spearman"),
        )
    )
r = pd.DataFrame(
    rows,
    columns="inputs pairs pearson spearman median_ratio_tree_to_cable slope spearman_with_um spearman_with_electrotonic".split(),
)
r.to_csv(DATA / "cable_summary.csv", index=False, float_format="%.4g")
print(r.round(3).to_string())
print(
    t.groupby("bin", sort=False)[["distance_um", "electrotonic_distance", "contrast_cable", "contrast_tree"]]
    .median()
    .round(4)
    .to_string()
)
