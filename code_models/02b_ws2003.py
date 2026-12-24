"""The protocol of Williams & Stuart (2003) in the layer 5 models: 40 nS peak conductance (0.5 ms rise, 5 ms decay, -64 mV)
at one site of the apical path. Half-width of the somatic response against distance, at four voltages, with and without
HCN and M currents. A response counts when its larger lobe points towards the reversal potential. The models have no sodium current, which the paper holds responsible for the effect at -50 mV.
"""

from cells import *

tt = (np.arange(3 * N) + 0.5) * DT
ws = np.exp(-tt / 5) - np.exp(-tt / 0.5)
ws = 40 * ws / ws.max()
PAPER = {-80.0: -0.19, -60.0: -0.38, -50.0: -1.60}


def job(i):
    ans = []
    if LAYER[i] != "VISp5":
        return ans
    for channels in (True, False):
        m = model(i, channels=channels)
        ap = longest_path(m, 4)
        if ap is None:
            return ans
        for mode in ("uniform", "soma"):
            for V in (-80.0, -70.0, -60.0, -50.0):
                v0, _ = hold(m, V, mode)
                for s in ap[0]:
                    y = respond(m, [s], ws, v0, -64.0)
                    ok = y.max() > max(-y.min(), 1e-9)
                    ans.append(
                        (IDS[i], channels, mode, V, m["dist"][s], lobe_width(y) if ok else np.nan, y.max())
                    )
    return ans


t = pd.DataFrame(
    sum(everyone(job), []),
    columns="cell HCN_and_M hold_mode voltage_mV distance_um half_width_ms peak_mV".split(),
)
t.to_csv(DATA / "ws2003_by_site.csv", index=False, float_format="%.6g")
r = []
for key, d in t.groupby(["HCN_and_M", "hold_mode", "voltage_mV"], sort=False):
    slope = [
        np.polyfit(x.distance_um / 100, x.half_width_ms, 1)[0]
        for _, x in d.dropna().groupby("cell")
        if len(x) >= 6
    ]
    r.append(
        (
            *key,
            len(slope),
            np.median(slope) if slope else np.nan,
            *(np.quantile(slope, [0.25, 0.75]) if slope else (np.nan,) * 2),
            PAPER.get(key[2], np.nan),
        )
    )
r = pd.DataFrame(
    r, columns="HCN_and_M hold_mode voltage_mV cells median_slope_ms_per_100um q25 q75 slope_in_paper".split()
)
r.to_csv(DATA / "ws2003_slopes.csv", index=False, float_format="%.5g")
print(r.round(3).to_string())
