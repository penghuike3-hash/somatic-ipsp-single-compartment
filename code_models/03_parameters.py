"""Longest basal and apical paths at -70 mV under other conductances, axial resistivities, templates and channel settings."""

from cells import *

g = template()
rows = []
SET = (
    [("manuscript setting", {}, 1.0)]
    + [(f"conductance x {k:g}", {}, k) for k in (0.25, 4.0, 16.0)]
    + [(f"axial resistivity {r:g} ohm cm", dict(ra=r), 1.0) for r in (70.0, 150.0, 200.0)]
    + [
        ("no HCN or M current", dict(channels=False), 1.0),
        ("capacitance set by recorded time constant", "tau", 1.0),
    ]
)


def job(i):
    ans, traces = [], np.full((len(SET), 2, 2, N), np.nan, "float32")
    for k, (name, kw, scale) in enumerate(SET):
        if kw == "tau":
            kw = dict(cap_scale=FIT.record_tau.iloc[i] / FIT.fit_tau.iloc[i])
        m = model(i, **kw)
        v0, _ = hold(m, -70.0)
        for j, kind in enumerate((3, 4)):
            path = longest_path(m, kind)
            if path is None:
                continue
            P, D = (respond(m, s, scale * g, v0, -75.0) for s in (path[0][:4], path[0][5:]))
            traces[k, j] = P, D
            s = scores(P, D)
            ok = np.isfinite(s).all()
            ans.append(
                (
                    IDS[i],
                    LAYER[i],
                    name,
                    ("basal", "apical")[j],
                    r_low(s) if ok else np.nan,
                    bool(free_excluded(s)) if ok else False,
                    half_width(P),
                    half_width(D),
                    P.max(),
                    D.max(),
                )
            )
    return ans, traces


out = everyone(job)
np.savez(CACHE / "parameters.npz", Y=np.array([o[1] for o in out]), settings=[s[0] for s in SET], ids=IDS)
t = pd.DataFrame(
    sum((o[0] for o in out), []),
    columns="cell layer setting path R_low excluded_free width_P_ms width_D_ms peak_P_mV peak_D_mV".split(),
)
t.to_csv(DATA / "parameters_by_cell.csv", index=False, float_format="%.6g")
s = (
    t.groupby(["path", "setting"], sort=False)
    .apply(
        lambda d: pd.Series(
            dict(
                cells=len(d),
                usable=d.R_low.notna().sum(),
                median_R_low=d.R_low.median(),
                q25=d.R_low.quantile(0.25),
                q75=d.R_low.quantile(0.75),
                excluded_R1_01=(d.R_low > 1.01).sum(),
                excluded_R1_02=(d.R_low > 1.02).sum(),
                excluded_free=d.excluded_free.sum(),
                wider=(d.width_D_ms > d.width_P_ms).sum(),
                peak_P=d.peak_P_mV.median(),
                peak_D=d.peak_D_mV.median(),
            )
        ),
        include_groups=False,
    )
    .reset_index()
)
s.to_csv(DATA / "parameters_summary.csv", index=False, float_format="%.5g")
print(s.round(4).to_string())
