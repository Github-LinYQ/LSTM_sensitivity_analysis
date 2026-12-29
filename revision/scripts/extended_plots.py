"""
Regenerate upgraded main-text Fig. 2, Fig. 4, Fig. 6, Fig. 8, and Fig. 11
directly from the aggregate CSVs in results/ (no confidential raw data or model weights required).
Run from the unpacked archive root:
    python scripts/extended_plots.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import matplotlib.patches as mpatches
from figure_style import WIDTH, export, style

style()

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

INK = "#173546"
BLACK = "#000000"
BLUE = "#146C91"
TERRACOTTA = "#BC4B22"
TEAL = "#16816D"
MUTED = "#4E6A7A"
LIGHT_BLUE = "#89B9CE"
MID_BLUE = "#5BA4CF"
RIVER_BLUE = "#2B7FB8"
GRID = "#CCD9DF"

SEEDS = [11, 23, 37, 53, 71]
SITES = [f"N{i}" for i in range(3, 10)]
FEATURES = ["WT", "pH", "EC", "Turb", "CODMn", "AN", "TP", "TN"]


def fmt_signed(val, prec):
    return f"{val:+.{prec}f}".replace("-", "−")


def _rbox(ax, x, y, w, h, fc="white", ec=INK, lw=0.9, pad=0.08, ls="-", zorder=3, alpha=1.0, rfrac=0.18):
    patch = FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={min(w, h)*rfrac}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha
    )
    ax.add_patch(patch)
    return patch


def draw_fig2():
    fig = plt.figure(figsize=(WIDTH, 6.80), facecolor="white")
    pale_bg, light_b, amber_l, amber_e = "#F4F7F9", "#D9EAF2", "#FCECC9", "#C4841D"

    def heading(y, letter, title):
        fig.text(0.012, y, letter, size=11, weight="bold", color=BLUE, va="center")
        fig.text(0.044, y, title, size=11, weight="bold", color=INK, va="center")

    def rule(y):
        fig.add_artist(Line2D([0.012, 0.988], [y, y], transform=fig.transFigure, color=GRID, lw=0.75))

    heading(0.976, "a", "Chronological partitioning and leakage-free preprocessing")
    ax_a = fig.add_axes([0.014, 0.818, 0.972, 0.138])
    ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 10); ax_a.axis("off")
    for sx, sw, col, t1, t2 in [
        (0.8, 56.4, BLUE, "Training (~70%, 21,449 h)", "Monthly EC curve, Z-score (μ, σ) & ±20% IQR"),
        (58.0, 19.8, TEAL, "Validation (15%)", "Early stopping"),
        (78.6, 20.6, TERRACOTTA, "Test (15%)", "SHAP & sensitivity"),
    ]:
        _rbox(ax_a, sx, 3.2, sw, 6.3, fc=col, ec=col, lw=0.8, pad=0.14, zorder=3)
        ax_a.text(sx + sw / 2, 7.45, t1, ha="center", va="center", color="white", size=10, weight="bold", zorder=4)
        ax_a.text(sx + sw / 2, 4.85, t2, ha="center", va="center", color="white", size=10, zorder=4)
    ax_a.plot([0.8, 99.2], [1.95, 1.95], color=INK, lw=0.9, zorder=2)
    for tx, tlab, ha in [(0.8, "1 Jan 2020", "left"), (57.6, "12 Jun 2022", "center"),
                         (78.2, "21 Dec 2022", "center"), (99.2, "30 Jun 2023", "right")]:
        ax_a.plot([tx, tx], [1.50, 2.40], color=INK, lw=0.9)
        ax_a.text(tx, 0.45, tlab, ha=ha, va="center", size=10, color=MUTED)

    rule(0.802)
    heading(0.778, "b", "72-hour sliding input window (historical DO withheld)")
    ax_b = fig.add_axes([0.014, 0.392, 0.972, 0.365])
    ax_b.set_xlim(0, 100); ax_b.set_ylim(-1.15, 9.65); ax_b.axis("off")
    channels = ["WT", "pH", "DO", "EC*", "Turb", "CODMn", "AN", "TP", "TN"]
    step_labels = ["t − 72", "t − 71", "t − 70", "…", "t − 3", "t − 2", "t − 1"]
    col_x = [11.5, 21.8, 32.1, 42.4, 50.4, 60.7, 71.0]
    col_w = [9.5, 9.5, 9.5, 7.2, 9.5, 9.5, 9.5]
    _rbox(ax_b, 10.2, -0.05, 71.8, 8.95, fc=pale_bg, ec=BLUE, lw=0.9, pad=0.08, ls="--", zorder=1, rfrac=0.08)
    _rbox(ax_b, 83.2, -0.05, 15.6, 8.95, fc="#FBF7F5", ec=TERRACOTTA, lw=0.9, pad=0.08, ls="--", zorder=1, rfrac=0.12)
    ax_b.text(46.1, 9.32, "Input predictor histories (72 hourly steps × 8 channels)", ha="center", va="center", size=10, weight="bold", color=BLUE)
    ax_b.text(91.0, 9.32, "Target (hour t)", ha="center", va="center", size=10, weight="bold", color=TERRACOTTA)
    for idx, ch in enumerate(channels):
        ry = 7.95 - idx * 0.98
        ax_b.text(9.3, ry + 0.36, ch, ha="right", va="center", size=10,
                  weight="bold" if ch in ("DO", "EC*") else "normal",
                  color=TERRACOTTA if ch == "DO" else (BLUE if ch == "EC*" else INK))
        if ch == "DO":
            _rbox(ax_b, 11.5, ry + 0.04, 69.0, 0.68, fc="white", ec=GRID, lw=0.9, pad=0.04, ls=":", zorder=2)
            ax_b.text(46.0, ry + 0.38, "Historical DO withheld (benchmarked against 1-h persistence)", ha="center", va="center", size=10, color=MUTED)
            _rbox(ax_b, 84.5, ry + 0.02, 13.0, 0.72, fc=TERRACOTTA, ec=TERRACOTTA, lw=0.9, pad=0.04, zorder=4)
            ax_b.text(91.0, ry + 0.38, "DO (t)", ha="center", va="center", size=10, weight="bold", color="white", zorder=5)
        else:
            fc_c, ec_c = (amber_l, amber_e) if ch == "EC*" else (light_b, "#6B9AB8")
            for cx, cw, sl in zip(col_x, col_w, step_labels):
                _rbox(ax_b, cx, ry + 0.04, cw, 0.68, fc=fc_c, ec=ec_c, lw=0.75, pad=0.04, zorder=3)
                ax_b.text(cx + cw / 2, ry + 0.38, sl, ha="center", va="center", size=10, color=INK, zorder=4)
    ax_b.text(10.3, -0.75, "*EC: hourly EC anomaly after subtracting the fixed training-period monthly median curve", ha="left", va="center", size=10, color=MUTED)

    rule(0.376)
    heading(0.352, "c", "Gated LSTM memory cell and multi-seed diagnostic workflow")
    ax_c = fig.add_axes([0.014, 0.012, 0.972, 0.322])
    ax_c.set_xlim(0, 100); ax_c.set_ylim(0, 10); ax_c.axis("off")
    _rbox(ax_c, 9.2, 1.8, 47.0, 7.6, fc=pale_bg, ec=INK, lw=1.0, pad=0.12, zorder=1, rfrac=0.09)
    ax_c.text(32.7, 8.82, "Gated LSTM cell across τ = t − 72 … t − 1", ha="center", va="center", size=10, weight="bold", color=INK)
    cy_top, hy_bot, gy = 7.35, 2.75, 3.85
    ax_c.annotate("", xy=(57.4, cy_top), xytext=(8.2, cy_top), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=10), zorder=2)
    for px, py, pw, fc, ec, lab in [
        (4.4, cy_top, 7.6, "#FFF1A8", "#B5951B", "C(τ−1)"), (60.6, cy_top, 6.2, "#FFF1A8", "#B5951B", "C(τ)"),
        (4.4, 2.75, 7.6, "#D6ECE3", TEAL, "H(τ−1)"), (60.6, 4.35, 6.2, "#D6ECE3", TEAL, "H(τ)"),
    ]:
        _rbox(ax_c, px - pw / 2, py - 0.61, pw, 1.22, fc=fc, ec=ec, lw=0.9, pad=0.04, zorder=5, rfrac=0.35)
        ax_c.text(px, py, lab, ha="center", va="center", size=10, weight="bold", color=INK, zorder=6)
    _rbox(ax_c, 10.6, 0.25, 8.4, 1.15, fc=amber_l, ec=amber_e, lw=0.9, pad=0.05, zorder=4)
    ax_c.text(14.8, 0.82, "X(τ)", ha="center", va="center", size=10, weight="bold", color=INK, zorder=5)
    ax_c.plot([8.2, 45.2], [hy_bot, hy_bot], color=INK, lw=1.0, zorder=2)
    ax_c.plot([14.8, 14.8], [1.40, hy_bot], color=INK, lw=1.0, zorder=2)
    for gx, act, glab, gcol in [(17.2, "σ", "f", BLUE), (26.4, "σ", "i", BLUE), (35.8, "tanh", "g", TEAL), (45.2, "σ", "o", BLUE)]:
        gw = 6.4 if act == "tanh" else 4.6
        ax_c.plot([gx, gx], [hy_bot, gy], color=INK, lw=0.95, zorder=2)
        _rbox(ax_c, gx - gw / 2, gy, gw, 1.15, fc=gcol, ec=INK, lw=0.85, pad=0.04, zorder=4)
        ax_c.text(gx, gy + 0.58, act, ha="center", va="center", size=10, weight="bold", color="white", zorder=5)
        ax_c.text(gx - gw / 2 - 0.55, gy + 0.58, glab, ha="right", va="center", size=10, weight="bold", color=INK)
    rx, ry = 0.155 / 0.0612, 0.155 / 0.219
    for ox, oy, sym in [(17.2, cy_top, "×"), (35.8, 5.75, "×"), (35.8, cy_top, "+"), (51.4, 5.15, "×")]:
        ax_c.add_patch(mpatches.Ellipse((ox, oy), 2 * rx, 2 * ry, facecolor="#E3EFF6", edgecolor=INK, lw=0.9, zorder=5))
        ax_c.text(ox, oy, sym, ha="center", va="center", size=10, weight="bold", color=INK, zorder=6)
    ax_c.annotate("", xy=(17.2, cy_top - ry), xytext=(17.2, gy + 1.15), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, mutation_scale=9))
    ax_c.plot([26.4, 26.4, 35.8 - rx], [gy + 1.15, 5.75, 5.75], color=INK, lw=0.95)
    ax_c.annotate("", xy=(35.8, 5.75 - ry), xytext=(35.8, gy + 1.15), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, mutation_scale=9))
    ax_c.annotate("", xy=(35.8, cy_top - ry), xytext=(35.8, 5.75 + ry), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, mutation_scale=9))
    ax_c.plot([51.4, 51.4], [cy_top, 6.95], color=INK, lw=0.95)
    _rbox(ax_c, 48.1, 6.02, 6.6, 0.92, fc="white", ec=TEAL, lw=0.85, pad=0.04, zorder=4)
    ax_c.text(51.4, 6.48, "tanh", ha="center", va="center", size=10, weight="bold", color=TEAL, zorder=5)
    ax_c.plot([51.4, 51.4], [6.02, 5.15 + ry], color=INK, lw=0.95)
    ax_c.plot([45.2, 45.2, 51.4 - rx], [gy + 1.15, 5.15, 5.15], color=INK, lw=0.95)
    ax_c.plot([51.4 + rx, 54.8, 54.8], [5.15, 5.15, 4.35], color=INK, lw=0.95)
    ax_c.annotate("", xy=(57.4, 4.35), xytext=(54.8, 4.35), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.95, mutation_scale=9))
    for by, bcol, l1, l2 in [
        (6.85, BLUE, "1–3 stacked LSTM layers", "5 random seeds (11–71)"),
        (3.65, TERRACOTTA, "Linear output layer", "Predicted next-hour DO (mg/L)"),
        (0.45, TEAL, "Post-hoc diagnostics", "SHAP & ΔI (mg/L), ΔS (pp)"),
    ]:
        _rbox(ax_c, 66.2, by, 33.0, 2.50, fc="white", ec=bcol, lw=1.1, pad=0.08, zorder=4, rfrac=0.14)
        ax_c.text(82.7, by + 1.65, l1, ha="center", va="center", size=10, weight="bold", color=bcol, zorder=5)
        ax_c.text(82.7, by + 0.72, l2, ha="center", va="center", size=10, color=INK, zorder=5)
    ax_c.plot([63.7, 64.9, 64.9], [4.35, 4.35, 8.10], color=INK, lw=1.0)
    ax_c.annotate("", xy=(66.2, 8.10), xytext=(64.9, 8.10), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9.5))
    ax_c.annotate("", xy=(82.7, 6.15), xytext=(82.7, 6.85), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9.5))
    ax_c.annotate("", xy=(82.7, 2.95), xytext=(82.7, 3.65), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9.5))
    export(fig, FIGURES / "Fig2_main")


def draw_fig4():
    s1 = pd.read_csv(RESULTS / "S1_Screening.csv").set_index("site")
    fig = plt.figure(figsize=(WIDTH, 5.50), facecolor="white")
    do_cmap = LinearSegmentedColormap.from_list("do_grad", ["#B63E1A", "#E59A7C", "#F6F3EC", "#7BB5D3", "#125E8A"])
    do_norm = Normalize(vmin=4.5, vmax=8.5)
    fig.text(0.015, 0.952, "Median DO (mg/L)", size=10, weight="bold", color=INK, va="center")
    cax = fig.add_axes([0.215, 0.936, 0.295, 0.030])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=do_cmap, norm=do_norm, orientation="horizontal", ticks=[4.5, 5.5, 6.5, 7.5, 8.5])
    cb.ax.tick_params(labelsize=10, length=2.2, pad=2, colors=INK)
    cb.outline.set_edgecolor(INK); cb.outline.set_linewidth(0.75)

    leg_ax = fig.add_axes([0.538, 0.916, 0.448, 0.068])
    leg_ax.set_xlim(0, 10); leg_ax.set_ylim(0, 2); leg_ax.axis("off")
    leg_ax.add_patch(Rectangle((0.08, 0.40), 0.65, 1.20, facecolor="#FFF5F1", edgecolor=TERRACOTTA, lw=1.7, zorder=3))
    leg_ax.text(0.92, 1.0, "Hypoxia hotspot (*: 82.1% of hypoxia)", va="center", ha="left", size=10, color=INK, weight="bold")

    ax = fig.add_axes([0.012, 0.015, 0.976, 0.875])
    ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis("off")
    ax.add_patch(Rectangle((0.3, 0.4), 99.4, 75.2, facecolor="#FAFCFD", edgecolor=GRID, lw=0.9, zorder=0))
    ax.add_patch(Polygon([[0.3, 0.4], [16.5, 0.4], [11.5, 29.0], [7.2, 62.0], [0.3, 64.0]], closed=True, facecolor="#E5F1F8", edgecolor="none", zorder=1))
    ax.text(1.6, 10.5, "Pearl River\nEstuary", ha="left", va="center", size=10, weight="bold", color=BLUE, zorder=2)

    def bezier(pts, lwo=7.0, lwi=4.2, dashed=False):
        path = MplPath(pts, [MplPath.MOVETO] + [MplPath.CURVE4] * (len(pts) - 1))
        if dashed:
            ax.add_patch(mpatches.PathPatch(path, facecolor="none", edgecolor=MID_BLUE, lw=lwi, ls="--", capstyle="round", zorder=2))
        else:
            ax.add_patch(mpatches.PathPatch(path, facecolor="none", edgecolor="#9CCAE3", lw=lwo, capstyle="round", zorder=2))
            ax.add_patch(mpatches.PathPatch(path, facecolor="none", edgecolor=RIVER_BLUE, lw=lwi, capstyle="round", zorder=2.1))

    for pts, lwo, lwi, dsh in [
        ([(98.8, 59.5), (95.0, 58.5), (92.0, 57.5), (89.5, 57.0)], 8.5, 5.2, False),
        ([(89.5, 57.0), (83.5, 55.5), (78.5, 48.5), (73.0, 50.0)], 8.5, 5.2, False),
        ([(73.0, 50.0), (67.5, 51.5), (62.0, 43.0), (56.5, 43.5)], 8.8, 5.4, False),
        ([(56.5, 43.5), (51.5, 48.0), (47.5, 60.0), (41.2, 61.5)], 6.6, 3.8, False),
        ([(41.2, 61.5), (35.5, 62.5), (30.5, 62.0), (24.8, 61.5)], 6.4, 3.7, False),
        ([(24.8, 61.5), (19.0, 60.5), (14.5, 55.0), (9.8, 52.0)], 6.4, 3.7, False),
        ([(9.8, 52.0), (6.0, 50.5), (3.2, 49.8), (0.8, 49.2)], 7.2, 4.2, False),
        ([(56.5, 43.5), (51.5, 39.0), (47.0, 30.5), (41.2, 27.5)], 6.4, 3.7, False),
        ([(41.2, 27.5), (30.5, 28.0), (21.0, 29.0), (11.5, 29.5)], 5.6, 3.2, False),
        ([(24.8, 61.5), (22.0, 49.5), (18.0, 38.0), (11.5, 29.5)], 3.8, 2.0, True),
        ([(11.5, 29.5), (7.0, 28.5), (3.8, 27.8), (0.8, 27.2)], 6.8, 4.0, False),
        ([(41.2, 27.5), (36.5, 22.0), (32.0, 15.8), (26.8, 11.5)], 6.2, 3.6, False),
        ([(26.8, 11.5), (21.5, 7.5), (18.0, 4.0), (14.5, 0.8)], 7.0, 4.1, False),
    ]:
        bezier(pts, lwo, lwi, dsh)

    for p0, p1 in [((82.5, 54.0), (79.5, 52.0)), ((66.0, 47.6), (63.0, 45.8)), ((49.6, 52.0), (47.3, 55.6)),
                   ((34.2, 62.2), (31.2, 62.0)), ((18.2, 58.2), (15.5, 56.0)), ((49.6, 36.2), (47.0, 32.8)),
                   ((27.8, 28.4), (24.3, 28.7)), ((35.0, 20.4), (32.4, 17.2))]:
        ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color="#0D4A70", lw=1.35, mutation_scale=10.5), zorder=3)

    ax.text(97.8, 71.5, "Upstream Dongjiang Mainstem (East → West)", ha="right", va="center", size=10, weight="bold", color=MUTED)
    ax.text(46.0, 71.5, "Northern distributary channel", ha="right", va="center", size=10, color=BLUE, weight="bold")
    ax.text(29.5, 38.5, "Southern distributary &\ntidal waterways", ha="center", va="center", size=10, color=BLUE)

    cw, ch, hh = 14.8, 14.4, 4.0
    for site, (cx, cy) in {"N1": (90.6, 58.0), "N2": (73.5, 50.0), "N3": (56.4, 43.2), "N4": (40.8, 61.5),
                           "N6": (23.4, 61.5), "N7": (8.5, 50.2), "N5": (40.4, 27.5), "N8": (10.0, 28.8), "N9": (26.5, 11.2)}.items():
        row = s1.loc[site]
        do_val, ec_val, hyp_h = float(row["DO_median"]), float(row["EC_median"]), int(row["eligible_hyp"])
        is_hot = site in ("N5", "N9")
        x0, y0 = cx - cw / 2, cy - ch / 2
        card_ec = TERRACOTTA if is_hot else INK
        ax.add_patch(Rectangle((x0 + 0.35, y0 - 0.45), cw, ch, facecolor="#DCE5EA", edgecolor="none", zorder=4, alpha=0.72))
        ax.add_patch(Rectangle((x0, y0), cw, ch, facecolor="#FFF6F2" if is_hot else "white", edgecolor="none", zorder=5))
        hdr_rgb = do_cmap(do_norm(do_val))
        lum = 0.299 * hdr_rgb[0] + 0.587 * hdr_rgb[1] + 0.114 * hdr_rgb[2]
        ax.add_patch(Rectangle((x0, y0 + ch - hh), cw, hh, facecolor=hdr_rgb, edgecolor="none", zorder=6))
        ax.plot([x0, x0 + cw], [y0 + ch - hh, y0 + ch - hh], color=card_ec, lw=0.6, zorder=6.5)
        ax.add_patch(Rectangle((x0, y0), cw, ch, facecolor="none", edgecolor=card_ec, lw=1.75 if is_hot else 0.95, zorder=7))
        ax.text(cx, y0 + ch - hh / 2, f"{site}*" if is_hot else site, ha="center", va="center", size=10, weight="bold", color="white" if lum < 0.58 else INK, zorder=8)
        ax.text(cx, y0 + 8.15, f"{do_val:.2f} mg/L", ha="center", va="center", size=10, weight="bold", color=INK, zorder=8)
        ax.text(cx, y0 + 5.00, f"{ec_val:,.1f} µS/cm", ha="center", va="center", size=10, color=INK, zorder=8)
        ax.text(cx, y0 + 1.95, f"Hyp: {hyp_h:,} h", ha="center", va="center", size=10, weight="bold" if is_hot else "normal", color=TERRACOTTA if is_hot else MUTED, zorder=8)

    ax.add_patch(Rectangle((49.0, 2.0), 49.6, 24.8, facecolor="white", edgecolor=GRID, lw=0.95, zorder=4))
    ax.text(50.5, 23.7, "Spatial hydrochemical contrasts (Data S1)", ha="left", va="center", size=10, weight="bold", color=BLUE, zorder=5)
    for idx_b, (btxt, by) in enumerate(zip([
        "• EC rises 39-fold (111.6 → 4,384.9 µS/cm).",
        "• DO rises from N3 to N4 (6.06 → 6.74 mg/L).",
        "• N5* & N9* differ 8.6-fold in EC yet hold 82.1%",
        "  (3,499 / 4,260 h) of recorded hypoxia.",
        "Schematic topology (not distance-interpolated).",
    ], [19.9, 16.3, 12.7, 9.4, 5.1])):
        ax.text(50.5, by, btxt, ha="left", va="center", size=10, color=MUTED if idx_b == 4 else INK, zorder=5)
    export(fig, FIGURES / "Fig4_main")


def draw_fig6():
    s3 = pd.read_csv(RESULTS / "S3_Models.csv")
    s10 = pd.read_csv(RESULTS / "S10_Test.csv").set_index("site").loc[SITES]
    fig = plt.figure(figsize=(WIDTH, 3.35), facecolor="white")
    y = np.arange(len(SITES))
    ax1 = fig.add_axes([0.068, 0.165, 0.242, 0.620])
    ax2 = fig.add_axes([0.352, 0.165, 0.265, 0.620])
    ax3 = fig.add_axes([0.665, 0.165, 0.195, 0.620])

    ax1.set_title("a  Test skill", loc="left", size=11, weight="bold", color=INK, pad=22)
    for k, site in enumerate(SITES):
        for dy, metric, col, mk in [(-0.16, "R2", BLUE, "o"), (0.16, "KGE", TEAL, "s")]:
            vals = s3[s3.site == site].sort_values("seed")[metric].to_numpy()
            ax1.plot([vals.min(), vals.max()], [k + dy, k + dy], color=col, lw=1.35, alpha=0.65, zorder=2)
            ax1.scatter(vals, np.full(5, k + dy), facecolors="white", edgecolors=col, s=13, lw=0.75, zorder=3)
            ax1.scatter(np.median(vals), k + dy, color=col, marker=mk, s=26, zorder=4)
    ax1.set_yticks(y, SITES); ax1.set_ylim(len(SITES) - 0.45, -0.55); ax1.set_xlim(0.35, 1.00)
    ax1.set_xticks([0.4, 0.6, 0.8, 1.0]); ax1.set_xlabel("Score", labelpad=3)
    ax1.grid(axis="x", color=GRID, lw=0.55); ax1.set_axisbelow(True)
    ax1.legend(handles=[Line2D([], [], marker="o", ls="-", color=BLUE, ms=4.5, lw=1.2, label="R²"),
                        Line2D([], [], marker="s", ls="-", color=TEAL, ms=4.5, lw=1.2, label="KGE")],
               loc="lower left", bbox_to_anchor=(-0.03, 1.00), ncol=2, fontsize=10, handlelength=1.1, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.1)

    ax2.set_title("b  RMSE & hypoxic bias", loc="left", size=11, weight="bold", color=INK, pad=22)
    h = 0.25
    ax2.barh(y - h, s10["ensemble_RMSE"], height=h * 0.92, color=BLUE, zorder=2)
    ax2.barh(y, s10["persistence_RMSE"], height=h * 0.92, color=LIGHT_BLUE, zorder=2)
    for k, site in enumerate(SITES):
        bval = s10.loc[site, "hyp_bias"]
        if pd.notna(bval):
            ax2.barh(k + h, bval, height=h * 0.92, color=TERRACOTTA, zorder=2)
        else:
            ax2.text(0.18, k + h, "—", ha="left", va="center", size=10, color=MUTED)
    ax2.set_yticks(y, [""] * len(SITES)); ax2.tick_params(axis="y", length=0)
    ax2.set_ylim(len(SITES) - 0.45, -0.55); ax2.set_xlim(0, 3.55); ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xlabel("DO (mg/L)", labelpad=3); ax2.grid(axis="x", color=GRID, lw=0.55); ax2.set_axisbelow(True)
    ax2.legend(handles=[Patch(fc=BLUE, label="RMSE"), Patch(fc=LIGHT_BLUE, label="Pers."), Patch(fc=TERRACOTTA, label="Bias")],
               loc="lower left", bbox_to_anchor=(-0.05, 1.00), ncol=3, fontsize=10, handlelength=0.85, handletextpad=0.25, columnspacing=0.55, borderaxespad=0.1)

    ax3.set_title("c  Hypoxia hits (266/867)", loc="left", size=11, weight="bold", color=INK, pad=22)
    hits, totals, falses = s10["true_positives"].to_numpy(), s10["hyp_n"].to_numpy(), s10["false_positives"].to_numpy()
    ax3.barh(y, hits, height=0.56, color=TEAL, zorder=2)
    ax3.barh(y, totals - hits, left=hits, height=0.56, color=TERRACOTTA, zorder=2)
    for k in range(len(SITES)):
        tot, hit, fa = int(totals[k]), int(hits[k]), int(falses[k])
        ax3.text(tot + 14, k, f"{hit}/{tot}" + (f" ({fa})" if fa > 0 else ""), ha="left", va="center",
                 size=10, weight="bold" if tot >= 100 else "normal", color=INK, clip_on=False)
    ax3.set_yticks(y, [""] * len(SITES)); ax3.tick_params(axis="y", length=0)
    ax3.set_ylim(len(SITES) - 0.45, -0.55); ax3.set_xlim(0, 440); ax3.set_xticks([0, 200, 400])
    ax3.set_xlabel("Hours", labelpad=3); ax3.grid(axis="x", color=GRID, lw=0.55); ax3.set_axisbelow(True)
    ax3.legend(handles=[Patch(fc=TEAL, label="Hit"), Patch(fc=TERRACOTTA, label="Miss")],
               loc="lower left", bbox_to_anchor=(-0.03, 1.00), ncol=2, fontsize=10, handlelength=0.95, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)
    export(fig, FIGURES / "Fig6_main")


def draw_fig8():
    h_df = pd.read_csv(RESULTS / "S6_SHAP.csv")
    cmap_abc = LinearSegmentedColormap.from_list("abc_order", ["#2A5B84", "#DFC276", "#9E3E3B"])
    colors = [mpl.colors.to_hex(cmap_abc(v)) for v in np.linspace(0.0, 1.0, len(FEATURES))]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(WIDTH, 3.28))
    for ax, g in zip(axes, ["Low", "Middle", "High"]):
        ax.set_title(g + " predictions", fontsize=11, weight="bold", color=INK, pad=6)
        t_mat = h_df[h_df.group == g].pivot(index="site", columns="feature", values="pct").loc[SITES, FEATURES]
        left = np.zeros(len(SITES))
        for i, feat in enumerate(FEATURES):
            ax.barh(SITES, t_mat[feat].values, left=left, height=0.67, label=feat, color=colors[i], edgecolor="white", lw=0.55)
            left += t_mat[feat].values
        ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Share (%)")
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=0.065, right=0.976, top=0.895, bottom=0.255, wspace=0.19)
    fig.legend(*axes[1].get_legend_handles_labels(), ncol=8, loc="lower center", bbox_to_anchor=(0.5, 0.002),
               columnspacing=1.02, handletextpad=0.35, handlelength=1.05, fontsize=10)
    export(fig, FIGURES / "Fig8_main")


def draw_fig11():
    s5 = pd.read_csv(RESULTS / "S5_EC.csv")
    s18 = pd.read_csv(RESULTS / "S18_Decomposition.csv")
    s19 = pd.read_csv(RESULTS / "S19_Temperature.csv")
    med = s18[s18.design == "Symmetric"].groupby(["site", "period"]).median(numeric_only=True)
    fig = plt.figure(figsize=(WIDTH, 7.05), facecolor="white")

    def heading(y_pos, letter, title):
        fig.text(0.012, y_pos, letter, size=11, weight="bold", color=BLACK, va="center")
        fig.text(0.050, y_pos, title, size=11, weight="bold", color=BLACK, va="center")

    def rule(y_pos):
        fig.add_artist(Line2D([0.012, 0.99], [y_pos, y_pos], transform=fig.transFigure, color=GRID, lw=0.75))

    heading(0.975, "a", "Change in absolute response (mg/L), pooled record")
    heat = med.xs("Record", level="period")[["delta_I_" + f for f in FEATURES]].loc[SITES]
    cmap = LinearSegmentedColormap.from_list("response_soft", ["#D47858", "#F1C4AE", "#FAFAFA", "#A7D3E3", "#5092B3"])
    ax_a = fig.add_axes([0.061, 0.715, 0.930, 0.215])
    im = ax_a.imshow(heat.values, aspect="auto", norm=Normalize(vmin=-0.12, vmax=0.12), cmap=cmap)
    ax_a.set_xticks(range(8), FEATURES, weight="bold", color=BLACK); ax_a.xaxis.tick_top()
    ax_a.set_yticks(range(7), heat.index, weight="bold", color=BLACK); ax_a.tick_params(length=0, pad=3, colors=BLACK)
    ax_a.spines["left"].set_visible(False); ax_a.spines["bottom"].set_visible(False)
    ax_a.vlines(np.arange(0.5, 7, 1), -0.5, 6.5, lw=1, color="white")
    ax_a.hlines(np.arange(0.5, 6, 1), -0.5, 7.5, lw=1, color="white")
    for (i, j), value in np.ndenumerate(heat.to_numpy()):
        ax_a.text(j, i, fmt_signed(value, 4), ha="center", va="center", size=10, color=BLACK)
    cax = fig.add_axes([0.366, 0.692, 0.32, 0.011])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-0.12, 0, 0.12])
    bar.set_ticklabels(["−0.12", "0", "+0.12"]); bar.ax.tick_params(length=0, pad=1, labelsize=10, colors=BLACK); bar.outline.set_visible(False)
    fig.text(0.305, 0.693, "Lower", ha="right", va="center", size=10, color=BLACK)
    fig.text(0.748, 0.693, "Higher", va="center", size=10, color=BLACK)

    rule(0.660); heading(0.635, "b", "Relative change in absolute response (%)")
    fig.legend(handles=[Patch(fc=BLUE, label="EC"), Patch(fc=TERRACOTTA, label="Other seven combined")],
               loc="center right", bbox_to_anchor=(0.995, 0.635), ncol=2, handlelength=1.1, handletextpad=0.4, borderaxespad=0.3, columnspacing=1.1, fontsize=10, labelcolor=BLACK)
    ax_b = fig.add_axes([0.158, 0.440, 0.822, 0.168])
    ax_b.set_yticks(range(4), ["N5 pooled", "N5 test", "N9 pooled", "N9 test"]); ax_b.set_ylim(3.57, -0.57)
    ax_b.set_xlim(-95, 98); ax_b.set_xticks([-80, -40, 0, 40, 80]); ax_b.set_axisbelow(True)
    ax_b.tick_params(length=0, pad=2, colors=BLACK); ax_b.spines["left"].set_visible(False); ax_b.spines["bottom"].set_visible(False)
    ax_b.grid(axis="x", color=GRID, lw=0.55); ax_b.axvline(0, color=BLACK, lw=0.8, zorder=2)
    for i, key in enumerate([(s, k) for s in ("N5", "N9") for k in ("Record", "Test")]):
        for group, offset, color in (("EC", -0.2, BLUE), ("other7", 0.2, TERRACOTTA)):
            value = med.loc[key, "change_" + group + "_pct"]
            ax_b.barh(i + offset, value, height=0.395, color=color)
            ax_b.text(value + (2.0 if value >= 0 else -2.0), i + offset, fmt_signed(value, 1), va="center", color=BLACK, ha="left" if value >= 0 else "right", size=10)

    rule(0.402); heading(0.378, "c", "N9 test period under symmetric and restricted EC offsets")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=4, mec=BLACK, mfc="white", label="Individual fit"),
                        Line2D([], [], ls="", marker="D", ms=5, color=TEAL, label="Median")],
               loc="center right", bbox_to_anchor=(0.995, 0.378), ncol=2, handlelength=1.0, handletextpad=0.3, borderaxespad=0.3, columnspacing=1.3, fontsize=10, labelcolor=BLACK)
    q_n9 = s18[(s18.site == "N9") & (s18.period == "Test")]
    for j, (key, title, left, limits, ticks, prec) in enumerate([
        ("delta_S_EC_pp", "EC share (percentage points)", 0.142, (-1, 17), [0, 5, 10, 15], 2),
        ("delta_I_EC", "Absolute EC response (mg/L)", 0.575, (-0.014, 0.042), [-0.01, 0, 0.02, 0.04], 4),
    ]):
        ax_c = fig.add_axes([left, 0.238, 0.29, 0.096])
        ax_c.set_ylim(1.6, -0.6); ax_c.set_xlim(limits); ax_c.set_xticks(ticks, ["0" if t == 0 else str(t).replace("-", "−") for t in ticks])
        ax_c.tick_params(length=0, pad=3, labelsize=10, colors=BLACK); ax_c.spines["left"].set_visible(False); ax_c.spines["bottom"].set_visible(False)
        ax_c.grid(axis="x", color=GRID, lw=0.55); ax_c.axvline(0, color=BLACK, lw=0.85)
        ax_c.set_yticks([0, 1], ["Symmetric", "Restricted"] if not j else ["", ""])
        ax_c.set_title(title, size=10, weight="bold", pad=4, x=0.62, color=BLACK)
        for i, label in enumerate(["Symmetric", "Restricted"]):
            vals = q_n9[q_n9.design == label].set_index("seed").loc[SEEDS, key].values
            ax_c.scatter(vals, i + np.linspace(-0.34, 0.34, 5), facecolors="white", edgecolors=BLACK, s=15, lw=0.8, zorder=3)
            center = np.median(vals)
            ax_c.scatter(1.025, i, color=TEAL, marker="D", s=22, zorder=4, transform=ax_c.get_yaxis_transform(), clip_on=False)
            ax_c.text(1.080, i, fmt_signed(center, prec), transform=ax_c.get_yaxis_transform(), va="center", ha="left", color=BLACK, size=10, weight="bold")

    rule(0.198); heading(0.173, "d", "Reference choice and matched coverage")
    fig.legend(handles=[Patch(fc=BLUE, label="All-hour reference"), Patch(fc=TEAL, label="WT-matched nonhypoxic")],
               loc="center right", bbox_to_anchor=(0.995, 0.173), ncol=2, handlelength=1.1, handletextpad=0.35, borderaxespad=0.3, columnspacing=1.0, fontsize=10, labelcolor=BLACK)
    ax_d = fig.add_axes([0.155, 0.045, 0.425, 0.105])
    for i, (site, period) in enumerate([("N5", "Record"), ("N5", "Test"), ("N9", "Record"), ("N9", "Test")]):
        m_all = np.median(s5[(s5.site == site) & (s5.period == period)].set_index("seed").loc[SEEDS, "delta_S"].values)
        sub19 = s19[(s19.site == site) & (s19.period == period)].set_index("seed").loc[SEEDS]
        m_wt = np.median(sub19["delta_S_EC"].values)
        ax_d.barh(i - 0.18, m_all, height=0.34, color=BLUE, alpha=0.92, zorder=2)
        ax_d.barh(i + 0.18, m_wt, height=0.34, color=TEAL, alpha=0.92, zorder=2)
        mh, th = int(sub19["matched_hours"].iloc[0]), int(sub19["hours"].iloc[0])
        ax_d.text(1.03, i, f"{fmt_signed(m_all, 2)} → {fmt_signed(m_wt, 2)} pp ({mh}/{th} h, {100.0 * mh / th:.0f}%)",
                  transform=ax_d.get_yaxis_transform(), va="center", ha="left", size=10, color=BLACK)
    ax_d.set_yticks(range(4), ["N5 pooled", "N5 test", "N9 pooled", "N9 test"]); ax_d.set_ylim(3.6, -0.6)
    ax_d.set_xlim(-3, 14); ax_d.set_xticks([0, 5, 10]); ax_d.tick_params(length=0, pad=2, colors=BLACK)
    ax_d.spines["left"].set_visible(False); ax_d.spines["bottom"].set_visible(False)
    ax_d.grid(axis="x", color=GRID, lw=0.55); ax_d.axvline(0, color=BLACK, lw=0.85, zorder=3)
    ax_d.set_xlabel("Median EC share contrast (percentage points)", labelpad=2, color=BLACK)
    export(fig, FIGURES / "Fig11_main")


if __name__ == "__main__":
    draw_fig2()
    draw_fig4()
    draw_fig6()
    draw_fig8()
    draw_fig11()
