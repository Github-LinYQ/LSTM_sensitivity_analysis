"""Generate Data S18 and Fig. 10 from the supplied aggregate CSVs, with no model files."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figure_style import WIDTH, export

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
FEATURES = ["WT", "pH", "EC", "Turb", "CODMn", "AN", "TP", "TN"]
OTHER = [f for f in FEATURES if f != "EC"]
SEEDS = [11, 23, 37, 53, 71]
KEYS = ["site", "period", "seed"]


def decompose():
    """Return fit-level contrasts for both EC offset designs."""
    features = pd.read_csv(RESULTS / "S4_Responses.csv")
    table = features.pivot(index=KEYS, columns=["subset", "feature"], values="I_mg_L")
    expected = {(f"N{i}", p, s) for i in range(3, 10)
                for p in ("Record", "Test") if (i, p) != (6, "Test") for s in SEEDS}
    assert set(table.index) == expected and len(features) == 16 * len(expected)
    assert np.isfinite(table.values).all() and (table.values >= 0).all()
    designs = []
    for label, file in [("Symmetric", "S5_EC.csv"), ("Restricted", "S15_Bounded.csv")]:
        effects = pd.read_csv(RESULTS / file).set_index(KEYS, verify_integrity=True)
        assert set(effects.index) == expected
        effects = effects.reindex(table.index)
        all_windows = table["All eligible"][FEATURES].copy()
        hypoxic = table["Hypoxia"][FEATURES].copy()
        # Only the EC response was recalculated under the second design.
        if label == "Restricted":
            all_windows["EC"] = effects.I_all
            hypoxic["EC"] = effects.I_hyp
        else:
            np.testing.assert_allclose(all_windows.EC, effects.I_all)
            np.testing.assert_allclose(hypoxic.EC, effects.I_hyp)
        out = effects[["n", "n_hyp", "events"]].copy()
        out.insert(0, "design", label)
        out["EC_all"] = all_windows.EC
        out["EC_hyp"] = hypoxic.EC
        out["other7_all"] = all_windows[OTHER].sum(axis=1)
        out["other7_hyp"] = hypoxic[OTHER].sum(axis=1)
        out["total_all"] = all_windows.sum(axis=1)
        out["total_hyp"] = hypoxic.sum(axis=1)
        for f in FEATURES:
            out["delta_I_" + f] = hypoxic[f] - all_windows[f]
        out["delta_I_other7"] = out.other7_hyp - out.other7_all
        out["delta_I_total"] = out.total_hyp - out.total_all
        np.testing.assert_allclose(out.delta_I_EC + out.delta_I_other7, out.delta_I_total,
                                   atol=1e-12)
        for group in ("EC", "other7", "total"):
            assert (out[group + "_all"] > 0).all()
            out["change_" + group + "_pct"] = 100 * out["delta_I_" + group] / out[group + "_all"]
        out["delta_S_EC_pp"] = 100 * (out.EC_hyp / out.total_hyp - out.EC_all / out.total_all)
        np.testing.assert_allclose(out.delta_I_EC, effects.delta_I, atol=1e-10)
        np.testing.assert_allclose(out.delta_S_EC_pp, effects.delta_S, atol=1e-10)
        designs.append(out.reset_index())
    result = pd.concat(designs, ignore_index=True)
    assert not result.isna().any().any()
    result.to_csv(RESULTS / "S18_Decomposition.csv", index=False)
    return result


INK, BLUE, TERRACOTTA, TEAL = "#173546", "#146C91", "#BC4B22", "#16816D"
GRID = "#CCD9DF"


def number(value, precision):
    return f"{value:+.{precision}f}".replace("-", "−")


def draw(data):
    """Use medians of paired contrasts, never differences of separate medians."""
    mpl.rcParams.update({
        "font.family": "Times New Roman", "font.size": 10, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.spines.bottom": False, "axes.edgecolor": GRID, "legend.frameon": False,
    })
    fig = plt.figure(figsize=(WIDTH, 6.38), facecolor="white")
    primary = data[data.design == "Symmetric"]
    med = primary.groupby(["site", "period"]).median(numeric_only=True)

    def heading(y, letter, title):
        fig.text(.012, y, letter, size=11, weight="bold", color=BLUE, va="center")
        fig.text(.055, y, title, size=11, weight="bold", va="center")

    def rule(y):
        fig.add_artist(Line2D([.012, .99], [y, y], transform=fig.transFigure,
                              color=GRID, lw=.75))

    heading(.976, "a", "Change in absolute response (mg/L), pooled record")
    heat = med.xs("Record", level="period")[["delta_I_" + f for f in FEATURES]]
    norm = Normalize(vmin=-.12, vmax=.12)
    cmap = LinearSegmentedColormap.from_list("response",
        ["#994022", "#ECA889", "#F8FAFB", "#86C3D8", "#0E567A"])
    ax = fig.add_axes([.061, .647, .932, .265])
    im = ax.imshow(heat.values, aspect="auto", norm=norm, cmap=cmap)
    ax.set_xticks(range(8), FEATURES, weight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(7), heat.index, weight="bold")
    ax.tick_params(length=0, pad=3)
    ax.vlines(np.arange(.5, 7, 1), -.5, 6.5, lw=1, color="white")
    ax.hlines(np.arange(.5, 6, 1), -.5, 7.5, lw=1, color="white")
    for (i, j), value in np.ndenumerate(heat.to_numpy()):
        ax.text(j, i, number(value, 4), ha="center", va="center", size=10,
                color="white" if abs(value) > .085 else INK)
    cax = fig.add_axes([.366, .619, .32, .013])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-.12, 0, .12])
    bar.set_ticklabels(["−0.12", "0", "+0.12"])
    bar.ax.tick_params(length=0, pad=1, labelsize=10)
    bar.outline.set_visible(False)
    fig.text(.305, .620, "Lower", ha="right", va="center", size=10)
    fig.text(.748, .620, "Higher", va="center", size=10)
    rule(.578)

    heading(.55, "b", "Relative change (%)")
    fig.legend(handles=[Patch(fc=BLUE, label="EC"), Patch(fc=TERRACOTTA, label="Other seven combined")],
               loc="center right", bbox_to_anchor=(1, .55), ncol=2, handlelength=1.1,
               handletextpad=.4, borderaxespad=.3, columnspacing=1.1, fontsize=10)
    ax = fig.add_axes([.161, .306, .82, .21])
    keys = [(s, k) for s in ("N5", "N9") for k in ("Record", "Test")]
    labels = ["N5 pooled", "N5 test", "N9 pooled", "N9 test"]
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.57, -.57)
    ax.set_xlim(-90, 94)
    ax.set_xticks([-80, -40, 0, 40, 80])
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=2)
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.axvline(0, color=INK, lw=.8, zorder=2)
    for i, key in enumerate(keys):
        for group, offset, color in (("EC", -.2, BLUE), ("other7", .2, TERRACOTTA)):
            value = med.loc[key, "change_" + group + "_pct"]
            ax.barh(i + offset, value, height=.399, color=color)
            inside = group == "other7"
            xpos = value + np.sign(value) * (-3.0 if inside else 1.65)
            ax.text(xpos, i + offset, number(value, 1), va="center",
                    color="white" if inside else color, ha="left" if inside or value > 0 else "right",
                    size=10, bbox=None)
    rule(.262)
    heading(.237, "c", "N9 test under two EC offset ranges")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, mec=INK, mfc="white",
                               label="Individual fit"),
                        Line2D([], [], ls="", marker="D", ms=5, color=TEAL, label="Median")],
               loc="center right", bbox_to_anchor=(1, .237), ncol=2, handlelength=1,
               handletextpad=.3, borderaxespad=.3, columnspacing=1.4, fontsize=10)
    q = data[(data.site == "N9") & (data.period == "Test")]
    for j, (key, title, left, limits, ticks, prec) in enumerate([
        ("delta_S_EC_pp", "EC share (percentage points)", .142, (-1, 17), [0, 5, 10, 15], 2),
        ("delta_I_EC", "Absolute EC response (mg/L)", .575, (-.014, .042), [-.01, 0, .02, .04], 4),
    ]):
        width = .29 if j == 0 else .29
        ax = fig.add_axes([left, .054, width, .119])
        ax.set_ylim(1.6, -.6)
        ax.set_xlim(limits)
        ax.set_xticks(ticks, ["0" if t == 0 else str(t).replace("-", "−") for t in ticks])
        ax.tick_params(length=0, pad=3, labelsize=10)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.axvline(0, color=INK, lw=.85)
        ax.set_yticks([0, 1], ["Symmetric", "Restricted"] if not j else ["", ""])
        ax.set_title(title, size=10, weight="bold", pad=5, x=.65, color=INK)
        for i, label in enumerate(["Symmetric", "Restricted"]):
            x = q[q.design == label].set_index("seed").loc[SEEDS, key].values
            y = i + np.linspace(-.355, .355, 5)
            ax.scatter(x, y, facecolors="white", edgecolors=INK, s=16, lw=.82, zorder=3)
            center = np.median(x)
            ax.scatter(1.025, i, color=TEAL, marker="D", s=23, zorder=4,
                       transform=ax.get_yaxis_transform(), clip_on=False)
            ax.text(1.082, i, number(center, prec), transform=ax.get_yaxis_transform(),
                    va="center", ha="left", color="#0E6A5A", size=10, weight="bold")
    FIGURES.mkdir(exist_ok=True)
    export(fig,FIGURES / "Fig10")

if __name__ == "__main__":
    draw(decompose())
