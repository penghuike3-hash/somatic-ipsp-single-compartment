"""Small numbers quoted in the text. 1: one compartment with different published waveforms, percentage of pairs above R = 1.01.
2: how far a change of decay or rise alone uses up the worst case 2 ln R. 3: do the published waveforms differ through decay or rise? (conductances only, 90 ms)
4: median contrast between the two groups on the longest paths with the average waveform (no leak correction)
"""

from importlib import import_module
import cells as C
from cells import *

sys.path.insert(0, str(HERE))
C10 = import_module("10_triples")
G, a, b, K = C10.G, C10.a, C10.b, C10.K
rec = np.load(CACHE / "recorded.npz")["Y"].astype(float)
rows = []
full = C.bank.copy()
edge = np.arange(N + 1) * DT


def L(w, s):
    return np.array(
        [(w * (np.exp(-x * edge[:-1]) - np.exp(-x * edge[1:])) / x)[..., :720].sum(-1) for x in s]
    ).T


def wave(d=1.0, r=1.0):
    C.bank = full.assign(d1=full.d1 * d, d2=full.d2 * d, r=full.r * r)
    w = template()
    C.bank = full
    return w


def each(**kw):
    C.bank = full.assign(**kw)
    w = template(which=slice(None))
    C.bank = full
    return w


for lab, name in (("slow", "0.06, 0.20, 0.34"), ("fast", "0.20, 0.40, 0.60")):
    S = Sensor(*C10.TRIPLES[name], DT)
    s = S.s
    g3 = np.array([1, -2, 1.0])
    for j, path in enumerate(("basal", "apical")):
        ok = np.isfinite(rec[:, j]).all((1, 2, 3))
        X = np.where(ok[:, None, None, None], rec[:, j], 1e-3)
        one = np.stack([C10.fitted(X[:, r].max(-1)) for r in (0, 1)], 1)[ok]
        x = C10.test(S, one[:, 0][:, a], one[:, 1][:, b])
        rows += [
            (f"compartment above R=1.01, {path}, %", lab, 100 * np.nanmean(x > 1.01)),
            (f"compartment above R=1, {path}, %", lab, 100 * np.nanmean(x > 1 + 1e-9)),
        ]
    for what, kw in (("decay x2.3", dict(d=2.3)), ("decay x6.3", dict(d=6.3)), ("rise x6", dict(r=6.0))):
        q = np.log(L(wave(**kw), s) / L(wave(), s))
        rows += [
            (f"{what}: spread R_f", lab, np.exp(np.ptp(q))),
            (f"{what}: contrast / 2 ln R_f", lab, q @ g3 / (2 * np.ptp(q))),
            (f"{what}: contrast", lab, q @ g3),
        ]
    m = full.mean(numeric_only=True)
    for what, w in (
        ("all", G),
        ("only decays and weights differ", each(r=m.r)),
        ("only rise differs", each(d1=m.d1, d2=m.d2, w1=m.w1, w2=m.w2)),
    ):
        q = np.log(L(w, s)) @ g3
        rows.append((f"SD of ln curvature of the ten waveforms, {what}", lab, q.std()))
par = np.load(CACHE / "parameters.npz")["Y"][:, 0].astype(float)
for lab, name in (("slow", "0.06, 0.20, 0.34"), ("fast", "0.20, 0.40, 0.60")):
    S = Sensor(*C10.TRIPLES[name], DT)
    for j, path in enumerate(("basal", "apical")):
        q = np.log((-5 * np.log1p(-par[:, j] / 5)) @ S.W[0].T) @ np.array([1, -2, 1.0])
        rows.append((f"median contrast on the longest path, {path}", lab, np.nanmedian(q[:, 1] - q[:, 0])))
t = pd.DataFrame(rows, columns="quantity rates value".split())
t.to_csv(DATA / "text_numbers.csv", index=False, float_format="%.5g")
print(t.round(4).to_string())
