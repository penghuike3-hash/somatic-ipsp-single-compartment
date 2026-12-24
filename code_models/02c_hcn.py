"""How strong must the apical HCN current be to give the site independence of Williams & Stuart (2003), and what is left
of the tolerance then? Layer 5 cells, HCN density multiplied by 1-16 (the current at rest stays compensated).
"""

from cells import *

tt = (np.arange(3 * N) + 0.5) * DT
ws = np.exp(-tt / 5) - np.exp(-tt / 0.5)
ws = 40 * ws / ws.max()
g = template()
FACT = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)


def job(i):
    ans = []
    base = model(i)
    ap = longest_path(base, 4)
    bas = longest_path(base, 3)[0]
    if ap is None:
        return ans
    for f in FACT:
        m = dict(base, hv=np.ascontiguousarray(base["hv"] * f))
        r_in = respond(m, [0], np.full(4 * N, 0.01), np.zeros(m["n"]), -75.0)[-1] / (0.01 * 5) * 1000
        for V in (-80.0, -70.0):
            v0, _ = hold(m, V, "uniform")
            E = -64.0 if V < -75 else -75.0
            q = abs(E - V)
            w = [lobe_width(respond(m, [s], ws, v0, -64.0)) for s in ap[0]]
            ok = np.isfinite(w)
            slope = np.polyfit(m["dist"][ap[0]][ok] / 100, np.array(w)[ok], 1)[0] if ok.sum() >= 6 else np.nan
            for path, s in (("apical", ap[0]), ("basal", bas)):
                P, D = respond(m, s[:4], g, v0, E), respond(m, s[5:], g, v0, E)
                x = scores(P, D, q)
                good = np.isfinite(x).all()
                ans.append(
                    (
                        IDS[i],
                        f,
                        V,
                        path,
                        slope if path == "apical" else np.nan,
                        r_in,
                        r_low(x) if good else np.nan,
                        bool(free_excluded(x)) if good else False,
                        half_width(P),
                        half_width(D),
                        rise_time(P),
                        rise_time(D),
                        D.max(),
                    )
                )
    return ans


t = pd.DataFrame(
    sum(everyone(job, np.flatnonzero(LAYER == "VISp5")), []),
    columns="cell HCN_factor voltage_mV path ws_slope_ms_per_100um input_resistance_MOhm R_low "
    "excluded_free width_P_ms width_D_ms rise_P_ms rise_D_ms peak_D_mV".split(),
)
t.to_csv(DATA / "hcn_by_cell.csv", index=False, float_format="%.6g")
s = (
    t.groupby(["path", "voltage_mV", "HCN_factor"], sort=False)
    .apply(
        lambda d: pd.Series(
            dict(
                cells=len(d),
                usable=d.R_low.notna().sum(),
                ws_slope=d.ws_slope_ms_per_100um.median(),
                input_resistance=d.input_resistance_MOhm.median(),
                median_R_low=d.R_low.median(),
                q25=d.R_low.quantile(0.25),
                q75=d.R_low.quantile(0.75),
                excluded_R1_01=(d.R_low > 1.01).sum(),
                excluded_R1_02=(d.R_low > 1.02).sum(),
                excluded_free=d.excluded_free.sum(),
                wider=(d.width_D_ms > d.width_P_ms).sum(),
                slower_rise=(d.rise_D_ms > d.rise_P_ms).sum(),
            )
        ),
        include_groups=False,
    )
    .reset_index()
)
s.to_csv(DATA / "hcn_summary.csv", index=False, float_format="%.5g")
print(s.round(3).to_string())
