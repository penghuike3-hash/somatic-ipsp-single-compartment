"""NEURON against the tree solver, for all cells: longest basal and apical path, soma at -70 mV and held at -60 and -80 mV.
Geometry is rebuilt from the SWC files here, not taken from the solver. Build the mechanisms first: cd mod && nrnivmodl
The holding current comes from the solver's steady state. NEURON settles on its own for 4 s and must reach the same soma voltage.
"""

import math
from multiprocessing import get_context
from cells import *

g = template()
mid = (np.arange(N) + 0.5) * DT


def geometry(i):
    row = CELLS.iloc[i]
    a = np.loadtxt(INPUTS / "swc" / f"{row.cell}.swc")
    a = a[np.isin(a[:, 1], (1, 3, 4))]
    where = {int(x): j for j, x in enumerate(a[:, 0])}
    par = np.array([-1] + [where[int(x)] for x in a[1:, 6]])
    step = a[1:, 2:5] - a[par[1:], 2:5]
    step[:, 2] *= row.stretch
    L = np.sqrt((step**2).sum(1))
    r = a[1:, 5]
    r0 = np.where(par[1:] == 0, r, a[par[1:], 5])
    ri = np.r_[0.0, L / (math.pi * r * r0)]  # MOhm at 100 ohm cm
    side = math.pi * (r + r0) * np.sqrt((r - r0) ** 2 + L**2) / 2
    area = np.zeros(len(a))
    area[0] = 4 * math.pi * a[0, 5] ** 2
    np.add.at(area, par[1:], side)
    area[1:] += side
    kids = [[] for _ in par]
    for j in range(1, len(par)):
        kids[par[j]].append(j)
    order = [0]
    for j in order:
        order += kids[j]
    dist = np.zeros(len(par))
    for j in order[1:]:
        dist[j] = dist[par[j]] + L[j - 1]
    prof = np.ones(len(par))
    ap = a[:, 1] == 4
    if LAYER[i] in ("VISp5", "VISp6a", "VISp6b") and ap.any():
        prof[ap] = np.minimum(30.0, -0.8696 + 2.087 * np.exp(3.6161 * dist[ap] / dist[ap].max()))
    return a[:, 0].astype(int), par, order, ri, area, prof, dist


def job(i):
    from neuron import h

    if not hasattr(h, "reviewhm"):
        h.nrn_load_dll(str(next((HERE / "mod").rglob("libnrnmech.so"))))
    h.load_file("stdrun.hoc")
    m = model(i)
    f = FIT.iloc[i]
    ident, par, order, ri, area, prof, dist = geometry(i)
    ans = []
    sec = [h.Section() for _ in par]
    for j in order:
        s = sec[j]
        d = math.sqrt(area[j] / math.pi)
        s.L = s.diam = d
        if j:
            s.Ra = ri[j] * math.pi * d / 0.02
            s.connect(sec[par[j]](0.5), 0)
        s.insert("reviewhm")
        k = 2.0 if j else 1.0
        s.cm = f.cm * k
        p = s(0.5).reviewhm
        p.gl = f.leak * k * 1e-3
        p.gh = f.h * prof[j] * 1e-3
        p.gm = 0.0675e-3
    clamp = h.IClamp(sec[0](0.5))
    clamp.delay = 0
    clamp.dur = 1e9
    soma = sec[0](0.5)
    syn = [h.GPlay(sec[0](0.5)) for _ in range(4)]
    tv = h.Vector(np.r_[mid, mid[-1] + DT])
    wave = [h.Vector(np.r_[g, g[-1]]) for _ in syn]
    paths = {k: longest_path(m, q) for k, q in (("basal", 3), ("apical", 4))}
    for V in (-70.0, -60.0, -80.0):
        E = -64.0 if V < -75 else -75.0
        v0, inj = hold(m, V, "soma")
        clamp.amp = inj * 1e-3
        for x in syn:
            x.g = 0
        h.secondorder = 0
        h.dt = 1.0
        h.finitialize(-70)
        if V != -70.0:
            for _ in range(4000):
                h.fadvance()
        settled = soma.v
        state = [(s(0.5).v, s(0.5).reviewhm.hh, s(0.5).reviewhm.mm) for s in sec]
        for name, path in paths.items():
            if path is None:
                continue
            for region, nodes in (("P", path[0][:4]), ("D", path[0][5:])):
                for x, z, q in zip(syn, wave, nodes):
                    c = np.flatnonzero(np.abs(dist - m["dist"][q]) < 1e-6)
                    assert len(c) >= 1
                    x.loc(sec[c[0]](0.5))
                    x.e = E
                    z.play(x._ref_g, tv, 1)
                h.secondorder = 2
                h.dt = DT
                h.finitialize(-70)
                for s, (u, hh, mm) in zip(sec, state):
                    p = s(0.5)
                    p.v = u
                    p.reviewhm.hh = hh
                    p.reviewhm.mm = mm
                h.fcurrent()
                v = [soma.v]
                for _ in range(N):
                    h.fadvance()
                    v.append(soma.v)
                for x, z in zip(syn, wave):
                    z.play_remove()
                    x.g = 0
                y = (np.array(v) - v[0]) * np.sign(E - V)
                y = (y[1:] + y[:-1]) / 2
                ref = respond(m, nodes, g, v0, E)
                ans.append(
                    (
                        IDS[i],
                        LAYER[i],
                        V,
                        name,
                        region,
                        settled,
                        y.max(),
                        ref.max(),
                        abs(y - ref).max() / ref.max(),
                        y,
                    )
                )
    for j in reversed(order):
        h.delete_section(sec=sec[j])
    return ans


if __name__ == "__main__":
    pick = range(206) if len(sys.argv) < 2 else [int(x) for x in sys.argv[1].split(",")]
    with get_context("fork").Pool(WORKERS, maxtasksperchild=4) as pool:
        out = sum(pool.imap(job, pick, chunksize=1), [])
    t = pd.DataFrame(
        [o[:-1] for o in out],
        columns="cell layer soma_mV path region neuron_settled_mV peak_neuron_mV peak_solver_mV max_rel_difference".split(),
    )
    Y = {(o[0], o[2], o[3], o[4]): o[-1] for o in out}
    rows = []
    for (cell, V, path), d in t.groupby(["cell", "soma_mV", "path"]):
        q = abs((-64.0 if V < -75 else -75.0) - V)
        s = scores(Y[cell, V, path, "P"], Y[cell, V, path, "D"], q)
        rows.append((cell, V, path, r_low(s) if np.isfinite(s).all() else np.nan))
    if len(sys.argv) < 2:
        t.to_csv(DATA / "neuron_check.csv", index=False, float_format="%.7g")
        pd.DataFrame(rows, columns="cell soma_mV path R_low_neuron".split()).to_csv(
            DATA / "neuron_R_low.csv", index=False, float_format="%.7g"
        )
    print(
        t.groupby(["soma_mV", "path", "region"])
        .agg(
            cells=("cell", "size"),
            worst=("max_rel_difference", "max"),
            median=("max_rel_difference", "median"),
            settle_error=("neuron_settled_mV", lambda v: abs(v - t.loc[v.index, "soma_mV"]).max()),
        )
        .to_string()
    )
    print(pd.DataFrame(rows).groupby([1, 2])[3].median())
