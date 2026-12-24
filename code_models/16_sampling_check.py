"""The assumptions of Theorem 2 at the rates used, and the estimator against exact compartments: 300 random pairs, solved at 1/32 of the bin width."""

from cells import *

pk = (bank.w1 + bank.w2).to_numpy()
rows = []
for s in (0.06, 0.1, 0.2, 0.3, 0.34, 0.4, 0.5, 0.6):
    rows.append(
        (
            f"max of 2 (p1 + p2) / L_s(f, 90), must stay below s + 2, s = {s}",
            (2 * pk / (transform(s) - transform(s, 90.0))).max(),
        )
    )
rng = np.random.default_rng(8)
f = 32
h = DT / f
n = N * f
T10 = template(n=n, dt=h, which=slice(None))
edge = np.arange(n + 1) * h
REPS = 300
A = np.zeros((REPS, 2, n))
K = rng.choice([0.0, 0.02, 0.05, 0.08, 0.12, 0.16], REPS)
for r in range(REPS):
    for q in (0, 1):
        mix = rng.dirichlet(np.full(10, 0.3))
        start = rng.uniform(0, 8)
        w = mix @ T10
        for d, a in zip(start + rng.uniform(0, 2, 4), rng.uniform(0.2, 1, 4)):
            m = int(round(d / h))
            A[r, q, m:] += a * w[: n - m]
        A[r, q] *= rng.uniform(0.02, 0.6) / A[r, q].max()
y = np.zeros((REPS, 2))
acc = np.zeros((REPS, 2))
X = np.empty((REPS, 2, N))
for j in range(n):
    lam = np.maximum(A[:, :, j] / 5 + K[:, None], 1e-12)
    inf = A[:, :, j] / lam
    p = -np.expm1(-lam * h)
    acc += inf + (y - inf) * p / (lam * h)
    y += p * (inf - y)
    if (j + 1) % f == 0:
        X[:, :, j // f] = acc / f
        acc[:] = 0
rows += [("smallest peak, mV", X.max(2).min()), ("largest peak, mV", X.max(2).max())]
for lab, (lo, sp) in {"slow": (0.06, 0.14), "fast": (0.2, 0.2)}.items():
    S = Sensor(lo, sp, DT)
    g = np.array([1, -2, 1.0])
    src = np.stack([A @ ((np.exp(-s * edge[:-1]) - np.exp(-s * edge[1:])) / s) for s in S.s], -1)
    D = np.log(src[:, 1] / src[:, 0]) @ g
    F = (-5 * np.log1p(-X / 5)) @ S.W[0].T + K[:, None, None] * ((X / (1 - X / 5)) @ S.w.T) / S.s
    Dh = np.log(F[:, 1] / F[:, 0]) @ g
    c = S.cost(X.max(2))
    rows += [
        (f"{lab}: largest error of the contrast", abs(Dh - D).max()),
        (f"{lab}: largest error / allowance", ((Dh - D) / c).max()),
        (f"{lab}: smallest allowance", c.min()),
        (f"{lab}: largest allowance", c.max()),
    ]
t = pd.DataFrame(rows, columns="quantity value".split())
t.to_csv(DATA / "sampling_check.csv", index=False, float_format="%.4g")
print(t.to_string())
