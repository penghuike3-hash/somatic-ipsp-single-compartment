"""Data for the introductory figure: one layer 5 cell with contacts on its longest basal and apical paths, somatic responses in the tree,
one compartment with the same mean conductance and matched peaks, and ln[F_D(s) / F_P(s)] against the rate s. No noise.
"""

from importlib import import_module
from cells import *

sys.path.insert(0, str(HERE))
N6 = import_module("06_noise")
g = template()
K10 = template(which=slice(None))
t = pd.read_csv(DATA / "parameters_by_cell.csv")
t = t[t.setting == "manuscript setting"].pivot(index="cell", columns="path", values="R_low")
lay = pd.Series(LAYER, IDS)
u = t[lay[t.index] == "VISp5"]
cell = (
    (np.log(u.apical / u.apical.median()) ** 2 + 4 * np.log(u.basal / u.basal.median()) ** 2).idxmin()
    if len(sys.argv) < 2
    else int(sys.argv[1])
)
i = int(np.flatnonzero(IDS == cell)[0])
m = model(i)
v0, _ = hold(m, -70.0)
S = np.r_[0.02:0.8:0.02]
edge = np.arange(N + 1) * DT
W = (np.exp(-np.outer(S, edge[:-1])) - np.exp(-np.outer(S, edge[1:]))) / S[:, None]


def lnF(y, k):
    return np.log((-5 * np.log1p(-y / 5)) @ (S[:, None] * W).T + k * (y / (1 - y / 5)) @ W.T)


def one(w, top, k):
    amp = 0.05
    for _ in range(14):
        amp *= np.clip(top / N6.compartment(amp * w[None], np.array([k])).max(), 0.2, 5)
    return N6.compartment(amp * w[None], np.array([k]))[0]


rows, tr = [], {}
k = Z["k"][i]
late = lambda w, d: np.r_[np.zeros(round(d / DT)), w[: N - round(d / DT)]]
for path, kind in (("basal", 3), ("apical", 4)):
    s, end = longest_path(m, kind)
    P, D = respond(m, s[:4], g, v0, -75.0), respond(m, s[5:], g, v0, -75.0)
    p1, d1 = one(g, P.max(), k), one(g, D.max(), k)
    d2 = one(late(g, 2.0), D.max(), k)
    tr |= {f"{path}_tree_P": P, f"{path}_tree_D": D, f"{path}_one_P": p1, f"{path}_one_D": d1}
    print(
        path,
        "sites um",
        m["dist"][s].round(0),
        "peaks",
        P.max().round(3),
        D.max().round(3),
        "R_low",
        t.loc[cell, path],
    )
    for name, y, x in (
        ("tree", D, P),
        ("one compartment, same onset", d1, p1),
        ("one compartment, 2 ms later", d2, p1),
    ):
        r = lnF(y, k) - lnF(x, k)
        rows += [(path, name, a, b) for a, b in zip(S, r - np.interp(0.2, S, r))]
    n = len(s)
    np.savetxt(CACHE / f"example_sites_{path}.txt", s, fmt="%d")
print("cell", cell, LAYER[i], "of", len(u), "k", k)
a = np.loadtxt(INPUTS / "swc" / f"{cell}.swc")
st = CELLS.stretch[i]
a = a[np.isin(a[:, 1], (1, 3, 4))]
print(a.shape, m["n"], st)
for path in ("basal", "apical"):
    s = np.loadtxt(CACHE / f"example_sites_{path}.txt", int)
    print(path, "node order same as file:", np.allclose(m["kind"][s], a[s, 1]), a[s, 2:4].round(0).tolist())
np.savez(
    CACHE / "example.npz",
    swc=a,
    basal=np.loadtxt(CACHE / "example_sites_basal.txt", int),
    apical=np.loadtxt(CACHE / "example_sites_apical.txt", int),
    cell=cell,
    **tr,
)
pd.DataFrame(rows, columns="path source rate_per_ms ln_ratio".split()).to_csv(
    DATA / "example_ratio.csv", index=False, float_format="%.6g"
)
pd.DataFrame(dict(time_ms=(np.arange(N) + 0.5) * DT, **tr)).to_csv(
    DATA / "example_traces.csv", index=False, float_format="%.6g"
)
