"""Forty random trials per region: every contact fails with probability 0.3, has a lognormal amplitude (CV 0.4, mean kept)
and an onset of 1 ms plus Gaussian jitter (SD 0.5 ms, clipped to +/- 1 ms, so that onsets stay within 2 ms).
Trials are simulated in the full tree, because contacts on one path interact."""

from cells import *

PAT = 40
EDGE = np.arange(N + 1) * DT


def area(t):
    t = np.maximum(t, 0)
    y = 0.0
    for r in bank.itertuples():
        for up, down, w in ((r.r, r.d1, r.w1), (1e-9, r.d2, r.w2)):
            tp = np.log(down / up) * up * down / (down - up)
            y = y + w / (np.exp(-tp / down) - np.exp(-tp / up)) * (
                -down * np.expm1(-t / down) + up * np.expm1(-t / up)
            )
    return y / 10


assert abs(np.diff(area(EDGE)) / DT - template()).max() < 1e-9


def job(i):
    m = model(i)
    v0, _ = hold(m, -70.0)
    out = np.full((2, 2, PAT, 200), np.nan)
    s = np.sqrt(np.log1p(0.16))
    for j, kind in enumerate((3, 4)):
        path = longest_path(m, kind)
        if path is not None:
            for r, sites in enumerate((path[0][:4], path[0][5:])):
                rng = np.random.default_rng([616, int(IDS[i]), j, r])
                for p in range(PAT):
                    gain = (rng.random(4) > 0.3) * rng.lognormal(-s * s / 2, s, 4) / 0.7
                    lag = 1 + np.clip(rng.normal(0, 0.5, 4), -1, 1)
                    w = np.stack([a * np.diff(area(EDGE - d)) / DT for a, d in zip(gain, lag)], 1)
                    out[j, r, p] = (
                        respond(m, sites, w, v0, -75.0).reshape(200, 4).mean(-1) if gain.any() else 0.0
                    )
    return out


Y = np.array(everyone(job))
np.savez(CACHE / "trials.npz", Y=Y.astype("float32"), ids=IDS)
mean = Y.mean(3)
sc = np.full((206, 2), np.nan)
for j in range(2):
    ok = np.isfinite(mean[:, j]).all((1, 2))
    sc[ok, j] = np.exp(np.maximum(clean(mean[ok, j], Sensor(0.06, 0.14, 0.5)), 0) / 2)
print(
    "median tolerance of the trial-averaged response, 0.5 ms bins, first triple: basal, apical",
    np.nanmedian(sc, 0),
)
pd.DataFrame(dict(cell=IDS, layer=LAYER, basal=sc[:, 0], apical=sc[:, 1])).to_csv(
    DATA / "trial_average_tolerance.csv", index=False, float_format="%.6g"
)
