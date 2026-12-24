"""Figures 1-6 from the result tables, 174 mm wide. python 09_figures.py DATA_FOLDER FIGURE_FOLDER [names]   (Fig. 1 also needs EXAMPLE = example.npz)"""

import os, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb

BAS, API, GREY, INK = "#1b5e8c", "#b8500f", "#6b6b6b", "#222222"
CHECK = None
D = F = None
WIDTH = 174 / 25.4
FORMATS = ("eps", "pdf", "png")
SLOW, FAST = "0.06, 0.20, 0.34", "0.20, 0.40, 0.60"
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "normal",
        "savefig.dpi": 600,
        "savefig.bbox": "standard",
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.1,
        "legend.labelspacing": 0.25,
    }
)
read = lambda name: pd.read_csv(D / f"{name}.csv")
tint = lambda c, a=0.16: tuple(
    1 - a + a * x for x in to_rgb(c)
)  # solid light colour: EPS has no transparency


def letter(ax, s, x=-0.2):
    ax.text(x, 1.06, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def grid(rows, cols, height, left=0.075, right=0.99, bottom=0.19, top=0.88, **kw):
    fig, ax = plt.subplots(rows, cols, figsize=(WIDTH, height), gridspec_kw=kw)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    return fig, ax


def save(fig, name):
    for ext in FORMATS:
        fig.savefig(F / f"{name}.{ext}")
    if CHECK:
        CHECK(fig, str(F / f"{name}.png"))
    plt.close(fig)


def pairs_axis(ax, ticks=(50, 100, 200, 400, 800)):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Stimulus–blank pairs per region")


def question():
    fig, ax = grid(1, 3, 2.75, wspace=0.42, left=0.02, right=0.975, bottom=0.17, width_ratios=(0.7, 1, 1))
    e = np.load(os.environ["EXAMPLE"])
    a = ax[0]
    s = e["swc"]
    at = {int(v): j for j, v in enumerate(s[:, 0])}
    par = np.array([at.get(int(p), -1) for p in s[:, 6]])
    x, y = s[:, 2] - s[0, 2], s[0, 3] - s[:, 3]
    k = np.flatnonzero(par >= 0)
    a.add_collection(
        LineCollection(
            np.stack([np.c_[x[k], y[k]], np.c_[x[par[k]], y[par[k]]]], 1), colors="#9a9a9a", linewidths=0.5
        )
    )
    a.plot(0, 0, "o", ms=6, color=INK, zorder=3)
    for path, col, mk in (("basal", BAS, "o"), ("apical", API, "s")):
        n = e[path]
        a.plot(x[n[:4]], y[n[:4]], mk, ms=4, color=col, mfc="white", zorder=4)
        a.plot(x[n[5:]], y[n[5:]], mk, ms=4, color=col, zorder=4)
    lo = y.min()
    a.set_aspect("equal")
    a.set_xlim(x.min() - 20, x.max() + 20)
    a.set_ylim(lo - 70, y.max() + 10)
    a.axis("off")
    a.set_anchor("SE")
    a.plot([x.max() - 100, x.max()], [lo - 25] * 2, color=INK, lw=1.4)
    a.text(x.max() - 50, lo - 38, "100 µm", ha="center", va="top", fontsize=8)
    a.plot([], [], "s", color=API, mfc="white", label="proximal")
    a.plot([], [], "s", color=API, label="distal")
    a.legend(
        loc="upper left", bbox_to_anchor=(0.012, 0.82), bbox_transform=fig.transFigure, handletextpad=0.1
    )
    fig.text(0.012, 0.925, "a", fontsize=10, fontweight="bold", va="bottom")
    a = ax[1]
    t = read("example_traces")
    norm = lambda v: v / v.max()
    tm = t.time_ms
    a.plot(tm, -norm(t.apical_one_P), color=GREY, lw=3.2, zorder=1, solid_capstyle="round")
    a.plot(tm, -norm(t.apical_one_D), color="#c9c9c9", lw=1.2, zorder=2)
    a.plot(tm, -norm(t.apical_tree_P), color=API, lw=1.4, ls="--")
    a.plot(tm, -norm(t.apical_tree_D), color=API, lw=1.4)
    for lab, kw in (
        ("tree, proximal", dict(color=API, ls="--")),
        ("tree, distal", dict(color=API)),
        ("one compartment, both", dict(color=GREY, lw=3.2)),
    ):
        a.plot([], [], label=lab, **kw)
    a.set(
        xlim=(0, 50),
        ylim=(-1.05, 0.44),
        yticks=[-1, -0.5, 0],
        xlabel="Time (ms)",
        ylabel="Somatic potential / peak",
    )
    a.legend(loc="upper right")
    letter(a, "b", -0.24)
    a = ax[2]
    r = read("example_ratio")
    r = r[r.path == "apical"]
    q = r[r.source == "tree"]
    X, Y = q.rate_per_ms.to_numpy(), q.ln_ratio.to_numpy()
    f = lambda v: np.interp(v, X, Y)
    a.plot(X, Y, color=API, label="tree")
    one = r[r.source == "one compartment, same onset"]
    two = r[r.source == "one compartment, 2 ms later"]
    a.plot(one.rate_per_ms, one.ln_ratio, color=GREY, lw=2.2, label="one compartment")
    a.plot(two.rate_per_ms, two.ln_ratio, color=GREY, ls=":", label="same, 2 ms later")
    a.plot([0.2, 0.6], [f(0.2), f(0.6)], color=INK, lw=0.8)
    a.plot([0.2, 0.4, 0.6], [f(0.2), f(0.4), f(0.6)], "s", color=API)
    mid = (f(0.2) + f(0.6)) / 2
    a.plot([0.4, 0.4], [f(0.4), mid], color=INK, lw=1.4)
    a.annotate(
        "half the\ncontrast",
        (0.4, (mid + f(0.4)) / 2),
        (0.5, 0.16),
        fontsize=8,
        va="center",
        arrowprops=dict(arrowstyle="-", lw=0.7, color=INK, shrinkB=1),
    )
    a.set(
        xlabel="Rate s (per ms)",
        ylabel="ln (distal / proximal transform)",
        xlim=(0, 0.8),
        xticks=[0, 0.2, 0.4, 0.6, 0.8],
    )
    a.set_ylim(-1.45, 1.0)
    a.legend(loc="upper right")
    letter(a, "c", -0.26)
    save(fig, "Fig1")


def distance():
    fig, ax = grid(1, 3, 2.7, wspace=0.4)
    a = ax[0]
    main = None
    hold = []
    for tag, ls, fill, lab in (("", "-", True, "0.77 nS"), ("_x0.1", ":", False, "0.077 nS")):
        t = read(f"locations_summary{tag}")
        t = t[(t.layer_group == "all") & (t.comparison == "perisomatic vs bin")]
        main = t if main is None else main
        for kind, col, mk in (("basal", BAS, "o"), ("apical", API, "s")):
            x = t[t.second.str.startswith(kind)]
            hold.append(
                a.plot(
                    x.distance_um,
                    x.median_R_low,
                    ls,
                    color=col,
                    marker=mk,
                    mfc=col if fill else "white",
                    label=f"{kind}, {lab}",
                    zorder=3,
                )
            )
            if fill:
                a.fill_between(x.distance_um, x.q25, x.q75, color=tint(col), lw=0, zorder=1)
    t = read("locations_summary")
    t = t[(t.layer_group == "all") & (t.comparison == "same bin")]
    a.plot(t.distance_um, t.median_R_low, "x", color=GREY, label="equally far", zorder=3)
    a.set(
        xlabel="Distance of distal contacts (µm)",
        ylabel="Lower limit $\\mathregular{R_{low}}$",
        ylim=(0.99, 1.36),
        xlim=(0, 710),
    )
    a.legend(loc="upper left")
    letter(a, "a", -0.25)
    a = ax[1]
    t = read("cable_by_pair")
    k = t.bin.str.startswith("basal")
    for m, col, lab, mk in ((~k, API, "apical", "s"), (k, BAS, "basal", "o")):
        a.plot(t.contrast_cable[m], t.contrast_tree[m], mk, ms=1.3, mew=0, color=tint(col, 0.55))
        a.plot([], [], mk, color=col, label=lab)
    a.plot([0, 0.6], [0, 0.6], color=INK, lw=0.9)
    a.text(0.5, 0.38, "equal", fontsize=8)
    r = read("cable_summary").iloc[0]
    a.text(0.98, 0.04, f"r = {r.pearson:.2f}", transform=a.transAxes, ha="right", fontsize=8)
    a.set(
        xlabel="Contrast from cable equation",
        ylabel="Contrast in the full tree",
        xlim=(-0.02, 0.62),
        ylim=(-0.12, 0.85),
    )
    a.legend(loc="upper left", handletextpad=0.2)
    letter(a, "b", -0.25)
    a = ax[2]
    q = read("triples_distance")
    x = main.distance_um.to_numpy()
    kind = main.second.str.split().str[0].to_numpy()
    for name, ls, fill in ((FAST, "-", True), (SLOW, ":", False)):
        y = q[q.rates == name].sort_values("bin").above_R_at_5pct.to_numpy()
        for kd, col, mk in (("basal", BAS, "o"), ("apical", API, "s")):
            a.plot(x[kind == kd], y[kind == kd], ls, color=col, marker=mk, mfc=col if fill else "white")
    a.plot([], [], "-", color=GREY, label="fast rates")
    a.plot([], [], ":", color=GREY, label="slow rates")
    a.plot([], [], "o", color=BAS, label="basal")
    a.plot([], [], "s", color=API, label="apical")
    a.set(
        xlabel="Distance of distal contacts (µm)",
        ylabel="Compartment excluded (%)",
        ylim=(0, 104),
        xlim=(0, 710),
    )
    a.legend(loc="lower right")
    letter(a, "c", -0.25)
    save(fig, "Fig2")


def meaning():
    fig, ax = grid(1, 3, 2.6, wspace=0.42)
    t = read("ratio_needed_by_cell")
    t = t[(t.leak_scale == 1) & (t.changed == "decay")]
    a = ax[0]
    for kind, col, ls in (("basal", BAS, "-"), ("apical", API, "--")):
        v = np.sort(t[t.path == kind].ratio_needed)
        a.step(v, 100 * np.arange(1, len(v) + 1) / len(v), ls, color=col, label=kind)
    a.set_xscale("log")
    a.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    a.minorticks_off()
    a.legend(loc="lower right")
    a.set(
        xlim=(1, 10),
        ylim=(0, 101),
        xlabel="Distal / proximal decay time",
        ylabel="Neurons imitated (%)",
    )
    letter(a, "a", -0.24)
    t = read("exact_by_cell")
    a = ax[1]
    for kind, col in (("basal", BAS), ("apical", API)):
        x = t[t.path == kind]
        n = len(x)
        for c, ls in (("R_low", "-"), ("R_exact_1pct", ":")):
            v = np.sort(x[c].fillna(np.inf))
            a.step(v, 100 * np.arange(1, n + 1) / n, ls, color=col)
    a.plot([], [], "-", color=GREY, label="necessary")
    a.plot([], [], ":", color=GREY, label="sufficient")
    a.legend(loc="lower right")
    a.text(1.003, 92, "basal", color=BAS, fontsize=8)
    a.text(1.145, 58, "apical", color=API, fontsize=8)
    a.set(
        xlim=(1, 1.2),
        ylim=(0, 101),
        xticks=[1, 1.05, 1.1, 1.15, 1.2],
        xlabel="Spread R",
        ylabel="Neurons imitated (%)",
    )
    letter(a, "b", -0.24)
    a = ax[2]
    w = read("onset_spread")
    for kind, col, mk in (("basal", BAS, "o"), ("apical", API, "s")):
        x = w[(w.path == kind) & (w.onset_spread_ms % 1 == 0)]
        a.plot(x.onset_spread_ms, x["median"], "-", color=col, marker=mk, label=kind, zorder=3)
        a.fill_between(x.onset_spread_ms, x.q25, x.q75, color=tint(col), lw=0, zorder=1)
    a.set(
        xticks=range(0, 9, 2),
        xlabel="Onset spread allowed (ms)",
        ylabel="Lower limit $\\mathregular{R_{low}}$",
        ylim=(0.998, 1.13),
    )
    a.legend(loc="upper right")
    letter(a, "c", -0.3)
    save(fig, "Fig3")


def voltage():
    fig, ax = grid(1, 3, 2.75, wspace=0.38, left=0.07)
    h = read("hcn_summary")
    s = read("ws2003_slopes")
    s = s[(s.hold_mode == "uniform")]
    e = read("hcn_rates")
    a = ax[0]
    for on, ls, lab, mfc in ((True, "-", "model", API), (False, ":", "no HCN or M current", "white")):
        x = s[s.HCN_and_M == on]
        a.plot(x.voltage_mV, x.median_slope_ms_per_100um, ls, color=API, marker="s", mfc=mfc, label=lab)
    p = s[s.HCN_and_M & s.slope_in_paper.notna()]
    a.plot(p.voltage_mV, p.slope_in_paper, "D", color=INK, label="recorded")
    a.axhline(0, color=GREY, lw=0.7)
    a.set(
        xlabel="Holding potential (mV)",
        ylabel="Half-width slope (ms per 100 µm)",
        ylim=(-2, 5.4),
        xticks=[-80, -70, -60, -50],
    )
    a.legend(loc="upper right")
    letter(a, "a", -0.2)
    a = ax[1]
    for V, ls, fill in ((-70, "--", False), (-80, "-", True)):
        x = h[(h.path == "apical") & (h.voltage_mV == V) & (h.HCN_factor > 0)]
        a.plot(
            x.HCN_factor,
            x.ws_slope,
            ls,
            color=API,
            marker="s",
            mfc=API if fill else "white",
            label=f"−{-V} mV",
        )
    a.axhline(0, color=GREY, lw=0.7)
    a.axhline(-0.19, color=INK, lw=0.9, ls=":", label="recorded, −80 mV")
    a.legend(loc="upper left")
    a.set(ylabel="Half-width slope (ms per 100 µm)")
    letter(a, "b", -0.22)
    a.set_ylim(-1.1, 2.7)
    b = ax[2]
    for name, col, lab in ((FAST, API, "fast"), (SLOW, GREY, "slow")):
        for V, ls, fill in ((-70, "--", False), (-80, "-", True)):
            x = e[(e.path == "apical") & (e.voltage_mV == V) & (e.rates == name) & (e.HCN_factor > 0)]
            b.plot(
                x.HCN_factor,
                x.above_R_at_5pct,
                ls,
                color=col,
                marker="s",
                mfc=col if fill else "white",
                label=f"{lab} rates, −{-V} mV",
            )
    b.set(ylabel="Compartment excluded (%)", ylim=(0, 162), yticks=range(0, 101, 20))
    b.legend(loc="upper left")
    letter(b, "c", -0.24)
    for a in ax[1:]:
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        a.minorticks_off()
        a.set_xlabel("HCN density (× fitted)")
    save(fig, "Fig4")


def rules():
    fig, ax = grid(
        2, 3, 4.9, wspace=0.36, hspace=0.62, left=0.075, bottom=0.1, top=0.94, width_ratios=(1, 1, 1.12)
    )
    t = read("swap_control")
    X = {200: 0, 800: 1, np.inf: 2}
    n = 0
    for i, (kind, col) in enumerate((("basal", BAS), ("apical", API))):
        for j, (c, lab) in enumerate((("x1", "0.77 nS"), ("x4", "3.1 nS"))):
            a = ax[i, j]
            q = t[(t.path == kind) & (t.conductance == c)]
            get = lambda rule, labels: q[(q.rule == rule) & (q["labels"] == labels)].sort_values("pairs")
            for rule, ls, mk, fill, name, cl in (
                ("contrast, fast rates", "-", "o", True, "contrast, fast", col),
                ("contrast, slow rates", ":", "o", False, "contrast, slow", col),
                ("rise 20-80 %", "--", "s", True, "rise time", GREY),
            ):
                x = get(rule, "true order")
                a.plot(
                    x.pairs.map(X),
                    x.tree_pct,
                    ls,
                    color=cl,
                    marker=mk,
                    mfc=cl if fill else "white",
                    label=name,
                )
            x = get("contrast, fast rates", "exchanged")
            a.plot(
                x.pairs.map(X),
                x.tree_pct,
                "-",
                color=INK,
                lw=0.8,
                marker=".",
                ms=3,
                label="fast, regions exchanged",
            )
            a.set_xticks(range(3), ["200", "800", "no noise"])
            a.set(
                xlabel="Pairs per region",
                title=f"{kind.capitalize()}, {lab}",
                ylim=(0, 103),
                xlim=(-0.15, 2.3),
            )
            letter(a, "abde"[n], -0.22 if j == 0 else -0.14)
            n += 1
            if j == 0:
                a.set_ylabel("Compartment excluded (%)")
    ax[0, 0].legend(loc="upper left")
    a = ax[0, 2]
    r = read("rise")
    for name, col, lab in ((FAST, INK, "fast"), (SLOW, GREY, "slow")):
        x = r[r.rates == name]
        a.plot(
            x.distal_filter_ms,
            x.excluded_pct_recorded_kinetics,
            "-",
            color=col,
            marker="o",
            label=f"{lab}, 5 % limit",
        )
        a.plot(
            x.distal_filter_ms,
            x.above_free_limit_pct,
            ":",
            color=col,
            marker="o",
            mfc="white",
            label=f"{lab}, mixture limit",
        )
    a.set(
        xlabel="Extra distal filter (ms)",
        ylabel="False exclusion (%)",
        ylim=(0, 152),
        yticks=range(0, 101, 20),
    )
    a.legend(loc="upper left")
    letter(a, "c", -0.24)
    a = ax[1, 2]
    q = read("intervals")
    for kind, col, mk, dx in (("apical", API, "s", 0.05), ("basal", BAS, "o", -0.05)):
        for rate, ls, fill in (("fast", "-", True), ("slow", ":", False)):
            y = [
                q[
                    (q.result == f"no noise, recorded kinetics, above {k} limit")
                    & (q.rates == rate)
                    & (q.path == kind)
                ].iloc[0]
                for k in ("recorded", "mixture")
            ]
            m = [v["mean"] for v in y]
            a.errorbar(
                [dx, 1 + dx],
                m,
                yerr=[[v["mean"] - v.low95 for v in y], [v.high95 - v["mean"] for v in y]],
                ls=ls,
                color=col,
                marker=mk,
                mfc=col if fill else "white",
                elinewidth=0.8,
                label=f"{kind}, {rate}",
            )
    a.set_xticks([0, 1], ["5 % limit", "any mixture"])
    a.set(
        ylabel="Compartment excluded (%)",
        ylim=(0, 128),
        yticks=range(0, 101, 20),
        xlim=(-0.3, 1.3),
    )
    a.legend(loc="upper left", ncols=2, columnspacing=1.0)
    letter(a, "f", -0.24)
    save(fig, "Fig5")


def noise():
    fig, ax = grid(1, 3, 2.85, wspace=0.24, left=0.07)
    g = read("recorded_in_noise")
    for a, kind, col in ((ax[0], "basal", BAS), (ax[1], "apical", API)):
        for rate, mk, fill, cl in (("slow", "o", False, col), ("fast", "s", True, GREY)):
            for c, ls, lab in (("x4", "-", "3.1 nS"), ("x1", ":", "0.77 nS")):
                y = g[(g.path == kind) & (g.conductance == c) & (g.rates == rate) & (g.source == "tree")]
                a.plot(
                    y.pairs,
                    y.recorded_5pct,
                    ls,
                    color=cl,
                    marker=mk,
                    mfc=cl if fill else "white",
                    label=f"{rate}, {lab}",
                )
        y = g[(g.path == kind) & (g.source == "one compartment")].groupby("pairs").recorded_5pct.max()
        a.plot(y.index, y, "-", color=INK, lw=0.9, label="false exclusion, worst")
        pairs_axis(a)
        a.set(title=kind.capitalize(), ylim=(0, 104))
        a.legend(loc="upper left")
    ax[0].set_ylabel("Compartment excluded (%)")
    a = ax[2]
    c = read("ceiling_summary")
    q = read("noise_power_summary_slow")
    q = q[(q.noise == "gaussian") & (q.conductance == "x1") & (q.allowed_R.astype(str) == "1.0")]
    n = [50, 100, 200, 400, 800]
    for kind, col, mk in (("basal", BAS, "o"), ("apical", API, "s")):
        r = c[(c.path == kind) & (c.kinetics == "matched")].iloc[0]
        a.plot(n, [r[f"ceiling_{k}"] for k in n], "--", color=col, label=f"{kind}, upper limit")
        x = q[q.path == kind]
        a.plot(x.pairs, x.mean_pct, "-", color=col, marker=mk, label=f"{kind}, test")
    pairs_axis(a)
    a.set(ylim=(0, 148), yticks=range(0, 101, 20))
    a.legend(loc="upper left", ncols=1)
    for a, s in zip(ax, "abc"):
        a.set_xlabel("Pairs per region")
        letter(a, s, -0.17 if s == "a" else -0.12)
    save(fig, "Fig6")


ALL = dict(question=question, distance=distance, meaning=meaning, voltage=voltage, rules=rules, noise=noise)
if __name__ == "__main__":
    D, F = Path(sys.argv[1]), Path(sys.argv[2])
    F.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or ALL:
        ALL[name]()
