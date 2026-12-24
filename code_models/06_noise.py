"""Detection in noise with one frequency triple (0.06, 0.20, 0.34 per ms) and a critical value calibrated on compartments.

Statistic: smallest value over 17 leaks of (contrast - allowances) / standard error, 64 blocks of stimulus-minus-blank means.
Responses are kept in 0.125 ms bins (sampling allowance of that step); the background is constant within its 0.5 ms bins.
Two noise models: 'resampled' draws from the cell's own recorded segments, 'gaussian' uses the covariance in 05_ceiling.py.
Trial variability: each evoked sweep is drawn from the 40 simulated trials of 03b_trials.py (failures, amplitude, jitter).
TRIPLE="lowest rate,spacing" in the environment selects other rates; output names end in _slow, _middle or _fast. The limits on the spread R
come from cells.limits (10_triples.py must have run) and base.mixture_limit.
Stages: calibrate, neurons. Output: noise_calibration.csv, noise_power_by_cell.csv, noise_power_summary.csv, noise_design.csv
"""

from importlib import import_module
from scipy.linalg import hadamard
from scipy.stats import beta as beta_dist, binom, t as student
from cells import *

sys.path.insert(0, str(HERE))
C5 = import_module("05_ceiling")
COV, SEG, NB = C5.COV, C5.SEG, C5.NB
LEVEL, REPS, BLOCKS = 3 / 64, 128, 64
H64 = hadamard(BLOCKS) / BLOCKS
NOMINAL = student.ppf(1 - LEVEL, BLOCKS - 1)
TRIPLE = tuple(float(x) for x in os.environ.get("TRIPLE", "0.06,0.14").split(","))
S = Sensor(*TRIPLE, DT)
FREE1 = mixture_limit(S.s)  # largest contrast between mixtures of the ten conductances
SUB = N // NB
TAG = {(0.06, 0.14): "_slow", (0.1, 0.2): "_middle", (0.2, 0.2): "_fast"}[TRIPLE]
KS = np.linspace(0, 0.16, 17)
GAMMA = np.array([1.0, -2.0, 1.0])
CHOL = {c: np.linalg.cholesky(v) for c, v in COV.items()}


def statistic(X, C, limits, precision=0.2):
    """X (n, 2, 800) means scaled to a 5 mV driving force, C (n, 63, 2, 200) contrasts, constant within 0.5 ms. One value per allowed spread."""
    n = len(X)
    X = np.minimum(X, 4.9)
    v = 1 / (1 - X / 5)
    s = S.s
    F0 = (-5 * np.log1p(-X / 5)) @ S.W[0].T
    F1 = (X * v) @ S.w.T / s
    cost = S.cost(X.max(-1).clip(min=0))
    ok = np.isfinite(cost)
    cost = np.where(ok, cost, 0)
    inside = lambda w: w.reshape(n, 2, 3, NB, SUB).sum(-1)
    c0 = np.einsum("ncGb,nGfb->nGcf", C, inside(v[:, :, None, :] * S.W[0]), optimize=True)
    c1 = np.einsum("ncGb,nGfb->nGcf", C, inside((v**2)[:, :, None, :] * S.w / s[:, None]), optimize=True)
    out = np.full((n, len(limits)), np.inf)
    kin = np.array([FREE1 if R == "free" else min(2 * np.log(R), FREE1) for R in limits])
    for k in KS:
        F = F0 + k * F1
        ok &= (F > 0).all((1, 2))
        F = np.where(F > 0, F, 1.0)
        c = (c0 + k * c1) / F[:, :, None, :]
        ok &= (np.sqrt((c**2).sum(2) / 63) <= precision).all((1, 2))
        D = np.log(F[:, 1] / F[:, 0]) @ GAMMA
        se = np.maximum(np.sqrt(((c @ GAMMA) ** 2).sum((1, 2)) / 63), 1e-30)
        out = np.minimum(out, (D - S.J - cost)[:, None] / se[:, None] - kin / se[:, None])
    out[~ok] = -np.inf
    return out


def coarse(y):
    return y.reshape(*y.shape[:-1], NB, SUB).mean(-1)


def noise(cell, pairs, model_, rng, n):
    """Hadamard contrasts (n, 64, 2, 200) of the block means of stimulus-minus-blank background."""
    size = np.full(BLOCKS, pairs // BLOCKS) + (np.arange(BLOCKS) < pairs % BLOCKS)
    if model_ == "gaussian":
        z = rng.standard_normal((n, BLOCKS, 2, NB)) @ CHOL[cell].T * np.sqrt(2 / size)[None, :, None, None]
    else:
        e = SEG[cell]
        m = len(e)
        p = np.full(m, 1 / m)
        cnt = np.stack(
            [
                rng.multinomial(k, p, size=(n, 2)).astype(float) - rng.multinomial(k, p, size=(n, 2))
                for k in size
            ],
            1,
        )
        z = cnt @ e / size[None, :, None, None]
    return z


def variable(trials, pairs, rng, n):
    """Block means of evoked responses drawn from a library of trials (2, patterns, 200)."""
    size = np.full(BLOCKS, pairs // BLOCKS) + (np.arange(BLOCKS) < pairs % BLOCKS)
    m = trials.shape[1]
    p = np.full(m, 1 / m)
    cnt = np.stack([rng.multinomial(k, p, size=(n, 2)) for k in size], 1) / size[None, :, None, None]
    return np.einsum("nbrm,rmt->nbrt", cnt, trials)


def values(cell, mean, pairs, model_, limits, seed, n=REPS, trials=None):
    """mean (2, 800) or (n, 2, 800) response in 0.125 ms bins. With trials (2, patterns, 200) the sweeps vary and mean gives only the shape inside 0.5 ms bins."""
    rng = np.random.default_rng(seed)
    z = noise(cell, pairs, model_, rng, n)
    if trials is not None:
        z = z + variable(trials, pairs, rng, n)
        mean = mean - np.repeat(coarse(mean), SUB, -1)
    z = np.einsum("gb,nbrt->ngrt", H64, z)
    return statistic(np.repeat(z[:, 0], SUB, -1) + mean, z[:, 1:], limits)


def compartment(wave, leak):
    """Passive responses (n, 200) to conductance drives (n, 800) in mV/ms at zero voltage."""
    y = np.zeros(len(wave))
    tr = np.empty((len(wave), N))
    for j in range(N):
        lam = wave[:, j] / 5 + leak
        inf = wave[:, j] / lam
        p = -np.expm1(-lam * DT)
        tr[:, j] = inf + (y - inf) * p / (lam * DT)
        y = y + p * (inf - y)
    return tr


def limit_compartments(delay, near, far, patterns=0):
    """Matched mean pulse, distal onsets 2 ms apart with equal tilted weights. Peaks in mV. (206, 2, 800).
    patterns > 0: instead a library (206, 2, patterns, 200) in which two contacts per onset fail (0.3) and vary in amplitude (CV 0.4).
    """
    g = template()
    shift = lambda d: np.r_[np.zeros(round(d / DT)), g[: N - round(d / DT)]] if d else g
    parts = ((g / 2, g / 2), (shift(delay), np.exp(0.4) * shift(delay + 2)))
    out = []
    for q, (part, target) in enumerate(zip(parts, (near, far))):
        w = part[0] + part[1]
        amp = np.full(206, 0.05)
        for _ in range(9):
            amp = amp * np.clip(target / compartment(amp[:, None] * w, Z["k"]).max(1), 0.2, 5)
        if not patterns:
            out.append(compartment(amp[:, None] * w, Z["k"]))
            continue
        rng = np.random.default_rng([617, q])
        s = np.sqrt(np.log1p(0.16))
        f = (
            (rng.random((206, patterns, 2, 2)) > 0.3)
            * rng.lognormal(-s * s / 2, s, (206, patterns, 2, 2))
            / 0.7
        ).mean(-1)
        w = np.einsum("i,ipk,kt->ipt", amp, f, np.array(part)).reshape(-1, N)
        out.append(compartment(w + 1e-12, np.repeat(Z["k"], patterns)).reshape(206, patterns, NB, 4).mean(-1))
    return np.stack(out, 1)


def many(fun, jobs):
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fun, jobs))


def calibrate(Y, step=4):
    """Critical value that holds the level in single compartments with matched kinetics, 2 ms onset spread and any delay. Stage 1: every fourth
    cell in all settings. Stage 2: all cells in the ten worst settings. Stage 3: 8192 replicates for the ten worst cells of each noise model,
    then 32768 new ones for the three worst."""
    peak = Y[:, 0, 0].max(-1)
    apical = np.where(np.isfinite(Y[:, 0, 1, 0, :1]), Y[:, 0, 1].max(-1), peak)
    sets = []
    for size, label in (
        (peak, "basal peaks"),
        (peak / 2, "half basal peaks"),
        (apical, "apical peaks"),
        (4 * peak, "4 x basal peaks"),
    ):
        for delay in (0, 4, 8):
            mu = limit_compartments(delay, *np.minimum(size, 3.5).T)
            for pairs in (64, 200, 800):
                sets += [(label, delay, pairs, model_, mu, None) for model_ in ("resampled", "gaussian")]
            if label in ("basal peaks", "4 x basal peaks"):
                lib = limit_compartments(delay, *np.minimum(size, 3.5).T, patterns=40)
                sets += [
                    (label + ", variable trials", delay, pairs, "resampled", mu, lib)
                    for pairs in (64, 200, 800)
                ]

    def run(k, i, seed):
        s = sets[k]
        return values(
            int(IDS[i]), s[4][i], s[2], s[3], [1.0], seed, trials=None if s[5] is None else s[5][i]
        )[:, 0]

    screen = lambda jobs, tag: pd.DataFrame(
        [(*a, x) for a, x in zip(jobs, many(lambda a: (run(*a, [tag, *a]) > 2.0).mean(), jobs))],
        columns=["set", "i", "screen"],
    )
    one = screen([(k, i) for k in range(len(sets)) for i in range(1, 206, step)], 31)
    rows = []
    n = 8192
    up = int(binom.ppf(0.975, n, 1 - LEVEL)) + 1
    worst = one.groupby("set").screen.agg(lambda v: v.nlargest(5).mean())
    keep = {
        m: [k for k in worst.sort_values(ascending=False).index if sets[k][3] == m][:5]
        for m in ("resampled", "gaussian")
    }
    two = screen([(k, i) for m in keep for k in keep[m] for i in range(206)], 34)
    for model_ in keep:
        w = list(two[two.set.isin(keep[model_])].sort_values("screen", ascending=False).head(10).itertuples())
        jobs = lambda ks, tag, blocks: [(k, [tag, w[k].set, w[k].i, b]) for k in ks for b in range(blocks)]

        def rerun(ks, tag, blocks):
            v = many(lambda a: run(w[a[0]].set, w[a[0]].i, a[1]), jobs(ks, tag, blocks))
            return np.array(v).reshape(len(ks), -1)

        need = np.sort(rerun(range(len(w)), 32, n // REPS), 1)[:, up - 1]
        c = max(NOMINAL, need.max())
        order = np.argsort(-need)[:3]
        for o, g in zip(order, rerun(order, 33, 256)):
            a = w[o]
            s = sets[int(a.set)]
            k = (g > c).sum()
            rows.append(
                (
                    model_,
                    c,
                    IDS[int(a.i)],
                    *s[:3],
                    need[o],
                    100 * (g > NOMINAL).mean(),
                    100 * k / len(g),
                    100 * beta_dist.ppf(0.975, k + 1, len(g) - k),
                )
            )
    r = pd.DataFrame(
        rows,
        columns="noise critical cell peaks distal_delay_ms pairs needed nominal_pct calibrated_pct calibrated_upper97_5_pct".split(),
    )
    r.to_csv(DATA / f"noise_calibration{TAG}.csv", index=False, float_format="%.6g")
    print("nominal critical value", NOMINAL)
    print(r.round(3).to_string(), flush=True)


def neurons(Y, names, trial):
    crit = max(pd.read_csv(p).critical.max() for p in DATA.glob("noise_calibration_*.csv"))
    allowed = [1.0, 1.01, 1.02, round(limits(rate_name(*TRIPLE))[0], 4), "free"]
    rows = []
    cond = {
        "x1": names.index("manuscript setting"),
        "x4": names.index("conductance x 4"),
        "x16": names.index("conductance x 16"),
    }
    plan = [(p, c, n, "resampled", False) for p in (0, 1) for c in cond for n in (64, 200, 800)]
    plan += [(p, "x1", n, "resampled", True) for p in (0, 1) for n in (200, 800)]
    # Gaussian noise with the covariance used in 05_ceiling.py, for the comparison with the upper limit
    plan += [(p, "x1", n, "gaussian", False) for p in (0, 1) for n in (64, 200, 800)]
    for p, c, n, m, var in plan:

        def one(i):
            y = Y[i, cond[c], p]
            if not np.isfinite(y).all():
                return None
            v = values(int(IDS[i]), y, n, m, allowed, [41, i, n, p], trials=trial[i, p] if var else None)
            return (v > crit).mean(0)

        for i, r in enumerate(many(one, range(206))):
            if r is not None:
                rows += [
                    (IDS[i], LAYER[i], ("basal", "apical")[p], c, n, m, var, str(R), x)
                    for R, x in zip(allowed, r)
                ]
    t = pd.DataFrame(
        rows, columns="cell layer path conductance pairs noise trial_variability allowed_R rate".split()
    )
    t["critical"] = crit
    t.to_csv(DATA / f"noise_power_by_cell{TAG}.csv", index=False, float_format="%.5g")
    s = (
        t.groupby(["path", "conductance", "noise", "trial_variability", "allowed_R", "pairs"], sort=False)
        .rate.agg(
            mean_pct=lambda v: 100 * v.mean(),
            median_pct=lambda v: 100 * v.median(),
            cells_at_80pct=lambda v: 100 * (v >= 0.8).mean(),
        )
        .reset_index()
    )
    s.to_csv(DATA / f"noise_power_summary{TAG}.csv", index=False, float_format="%.5g")
    print(
        s[(s.noise == "resampled") & ~s.trial_variability]
        .pivot_table(
            index=["path", "conductance", "allowed_R"], columns="pairs", values="mean_pct", sort=False
        )
        .round(1)
        .to_string()
    )
    print(s[s.trial_variability].round(1).to_string())


if __name__ == "__main__":
    f = np.load(CACHE / "parameters.npz")
    Y = f["Y"].astype(float)
    names = list(f["settings"])
    if "neurons" not in sys.argv[1:]:
        calibrate(Y)
    if "calibrate" not in sys.argv[1:]:
        neurons(Y, names, np.load(CACHE / "trials.npz")["Y"].astype(float))
