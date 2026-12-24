"""Figure of the real pairs. python 23_figure.py DATABASE DATA_FOLDER FIGURE_FOLDER MODEL_TABLES (folder with triples.csv)"""

from synphys import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

PV, SST, GREY, INK = "#1b5e8c", "#b8500f", "#6b6b6b", "#222222"
CHECK = None
WIDTH = 174 / 25.4
FORMATS = ("eps", "pdf", "png")
tint = lambda c, a: tuple(1 - a + a * x for x in to_rgb(c))  # solid light colour: EPS has no transparency
plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "ps.fonttype": 42,
        "pdf.fonttype": 42,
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
        "savefig.dpi": 600,
        "savefig.bbox": "standard",
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
    }
)


def draw(db, data, out, cell=16559):
    A, _ = load(db)
    K = noise_model(A)
    Y = pd.read_csv(Path(data) / "synapses.csv")
    W = pd.read_csv(Path(data) / "same_cell_pairs.csv")
    infl = pd.read_csv(Path(data) / "repeatability.csv")
    infl = infl[infl.check.str.startswith("same") & (infl.rates == "fast")].robust_sd_of_z.iloc[0]
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 5.1), gridspec_kw=dict(wspace=0.42, hspace=0.52))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.09, top=0.94)
    a = ax[0, 0]
    for cls, col, lab in (("pvalb", PV, "PV input"), ("sst", SST, "SST input")):
        r = A[(A.post == cell) & (A.pre_cre == cls)].sort_values("nav").iloc[-1]
        t = r.t0 * 1e3 + np.arange(r.y.size) * DT
        pre = (t > -9) & (t < -0.5)
        B = np.stack([np.ones(t.size), np.exp(-t / r.tau)])
        z = r.y * 1e3
        z = z - np.linalg.solve(B[:, pre] @ B[:, pre].T, B[:, pre] @ z[pre]) @ B
        s = np.convolve(z, np.ones(5) / 5, "same")
        k = (t > -6) & (t < min(18, t[-1] - 3 * DT))
        m = -s[k & (t > 0.3)].min()
        a.plot(t[k], s[k] / m, color=col, label=f"{lab}, {m:.2f} mV")
    a.set(
        xlabel="Time from presynaptic spike (ms)",
        ylabel="Potential / peak",
        ylim=(-1.12, 0.55),
        yticks=[-1, -0.5, 0],
    )
    a.legend(loc="upper right", labelspacing=0.2)
    a = ax[0, 1]
    A["C"], A["se"] = np.array([contrast(r.y, r.t0, r.tau, RATES["fast"], K) for r in A.itertuples()]).T
    q = A.pivot_table(index="syn", columns="holding", values=["C", "se"]).dropna()
    q = q[np.hypot(q.se[-55.0], q.se[-70.0]) < 0.2]
    a.errorbar(
        q.C[-70.0],
        q.C[-55.0],
        infl * q.se[-55.0],
        infl * q.se[-70.0],
        fmt="o",
        ms=3,
        color=GREY,
        ecolor=tint(GREY, 0.45),
        elinewidth=0.6,
    )
    a.plot([-0.1, 0.5], [-0.1, 0.5], color=INK, lw=0.9)
    a.set(
        xlabel="Contrast at −70 mV",
        ylabel="Contrast at −55 mV",
        xlim=(-0.12, 0.56),
        ylim=(-0.12, 0.56),
    )
    a.text(0.56, 0.43, "equal", fontsize=8, ha="right")
    a = ax[1, 0]
    g = np.random.default_rng(4)
    for x, name, col in ((0, "pvalb-pvalb", PV), (1, "sst-sst", SST), (2, "pvalb-sst", INK)):
        w = W[W.pair == name]
        j = x + g.uniform(-0.24, 0.24, len(w))
        a.errorbar(j, w.d_fast, w.se_fast, fmt="o", ms=3, color=col, ecolor=tint(col, 0.4), elinewidth=0.6)
        a.plot([x - 0.32, x + 0.32], [w.d_fast.median()] * 2, color=col, lw=2.2)
    a.axhline(0, color=GREY, lw=0.7)
    lim = 2 * np.log(np.cosh(0.2)) + 2 * np.log(model_limits(sys.argv[4])["fast"][0])
    a.axhline(lim, color=INK, lw=0.9, ls=":", label="limit, fast rates")
    a.legend(loc="upper left", borderaxespad=0.1)
    a.set_xticks([0, 1, 2], ["PV − PV", "SST − SST", "SST − PV"])
    a.set(ylabel="Difference in contrast", xlim=(-0.45, 2.45), ylim=(-0.31, 0.4))
    a = ax[1, 1]
    t = pd.read_csv(Path(data) / "real_auc.csv").iloc[::-1].reset_index(drop=True)
    a.errorbar(t.auc, t.index, xerr=[t.auc - t.low95, t.high95 - t.auc], fmt="o", color=INK, elinewidth=1)
    a.axvline(0.5, color=GREY, lw=0.7)
    a.set_yticks(t.index, ["Half-width", "Rise time", "Contrast, fast", "Contrast, middle", "Contrast, slow"])
    a.set(
        xlabel="AUC, SST − PV against same class",
        xlim=(0.4, 1.02),
        ylim=(-0.6, 4.6),
    )
    for b, s, x in zip(ax.ravel(), "abcd", (-0.17, -0.17, -0.17, -0.42)):
        b.text(x, 1.05, s, transform=b.transAxes, fontsize=10, fontweight="bold", va="bottom")
    for ext in FORMATS:
        fig.savefig(Path(out) / f"Fig7.{ext}")
    if CHECK:
        CHECK(fig, str(Path(out) / "Fig7.png"))
    plt.close(fig)


if __name__ == "__main__":
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    draw(*sys.argv[1:4])
