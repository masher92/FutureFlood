import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, PowerNorm, ListedColormap, BoundaryNorm, TwoSlopeNorm
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from scipy.stats import linregress
import os, sys
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../2_ProcessEvents'))  # find config.py from any working directory
from config import PAPER_FIG_DIR, SLIDE_FIG_DIR


# ----------------------------------------------------------------
# Paper figures: saved into the Overleaf clone with a fixed name, then sent with Scripts/push_paper_figures.sh
# ----------------------------------------------------------------

def save_paper_figure(name, fig=None, raster=False, dpi=300):
    """Save fig (default: the current figure) as PAPER_FIG_DIR/<name>.pdf, the file that main.tex includes with \\includegraphics{figures/<name>}.
    raster=True saves a PNG instead: use it for maps with many points or cells, which make a large, slow PDF.
    Keep the name the same between runs, so that the paper does not need a change."""
    os.makedirs(PAPER_FIG_DIR, exist_ok=True)
    fig = fig or plt.gcf()
    fp = PAPER_FIG_DIR + name + (".png" if raster else ".pdf")
    fig.savefig(fp, dpi=dpi, bbox_inches="tight")
    print("Saved paper figure:", fp)
    return fp

def save_slide_figure(name, fig=None, dpi=200):
    """Save fig (default: the current figure) as SLIDE_FIG_DIR/<name>.png, for a presentation. Returns the path."""
    os.makedirs(SLIDE_FIG_DIR, exist_ok=True)
    fp = SLIDE_FIG_DIR + name + ".png"
    (fig or plt.gcf()).savefig(fp, dpi=dpi, bbox_inches="tight", transparent=True)
    print("Saved slide figure:", fp)
    return fp


def make_plots(variable, df, axs, row_num, region):
    """Annual event count (variable='count') or annual mean of a column, with 5-year rolling mean and trend."""
    annual = df.groupby("start_year", observed=True).size() if variable == 'count' else df.groupby("start_year", observed=True)[variable].mean()
    rolling = annual.rolling(window=5, center=True, min_periods=5).mean()
    slope, intercept, r_value, p_value, std_err = linregress(annual.index, annual.values)
    trend = intercept + slope * annual.index
    axs[row_num].plot(rolling.index, rolling, linewidth=4, color='darkorange')
    axs[row_num].plot(annual.index, annual.values, linewidth=1, markersize=2, color='royalblue')
    axs[row_num].plot(annual.index, trend, linestyle="--", linewidth=3, color='green', label=f"Trend: {slope:+.2f} events/yr, \n p={p_value:.3f}")
    axs[row_num].set_ylabel(region, fontsize=15); axs[row_num].grid(alpha=0.2); axs[row_num].legend()



# ── Area maps: per-unit statistics (spatial.area_stats) as before | after | change (| % change) ────────────────────
def block_outline(ax, occ, grid, lw=1.0):
    """Outline of the occupied blocks: draws only the edges whose neighbour is empty."""
    GX, GY = grid; h = (GX[1] - GX[0]) / 2; padded = np.pad(occ, 1, constant_values=False); segs = []
    for i, j in zip(*np.nonzero(occ)):  # rows -> GY, cols -> GX
        x, y = GX[j], GY[i]
        if not padded[i, j + 1]: segs.append([(x - h, y - h), (x + h, y - h)])      # empty below
        if not padded[i + 2, j + 1]: segs.append([(x - h, y + h), (x + h, y + h)])  # empty above
        if not padded[i + 1, j]: segs.append([(x - h, y - h), (x - h, y + h)])      # empty left
        if not padded[i + 1, j + 2]: segs.append([(x + h, y - h), (x + h, y + h)])  # empty right
    lc = LineCollection(segs, colors="black", linewidths=lw, zorder=100, capstyle="projecting"); lc.set_clip_on(False); ax.add_collection(lc)

def area_map(ax, s, cmap, title, label, vmin=None, vmax=None, gamma=None, diverging=False, extend="neither", grid=None, shapes=None, fontsize=13, norm=None, shrink=0.95,
             orientation="vertical"):
    """One map of a series indexed by spatial unit (spatial.area_stats). Blocks (gx, gy) are drawn as a grid: grid (spatial.block_grid) gives
    every panel the same extent and outlines the blocks. With shapes (spatial.area_shapes) the units are polygons, light grey where empty.
    norm overrides the colour scale; shrink sets the colourbar length, orientation its direction. Returns the colourbar."""
    if norm is not None: kw = dict(norm=norm)
    elif diverging: kw = dict(vmin=-vmax, vmax=vmax)
    elif gamma is not None: kw = dict(norm=PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax))
    else: kw = dict(vmin=vmin, vmax=vmax)
    if shapes is not None:
        norm = kw.get("norm") or Normalize(kw["vmin"], kw["vmax"])
        shapes.assign(val=s.reindex(shapes.index)).plot(column="val", ax=ax, cmap=cmap, norm=norm, edgecolor="grey", linewidth=0.4, missing_kwds={"color": "lightgrey"})
        pc = ScalarMappable(norm=norm, cmap=cmap)
    else:
        z = s.unstack("gx").sort_index() if grid is None else s.unstack("gx").reindex(index=grid[1], columns=grid[0])
        pc = ax.pcolormesh(z.columns, z.index, z.to_numpy(), cmap=cmap, shading="nearest", zorder=1, **kw)
        if grid is not None: block_outline(ax, np.isfinite(z.to_numpy()), grid); ax.set_xlim(grid[0][0], grid[0][-1]); ax.set_ylim(grid[1][0], grid[1][-1])
    cb = plt.colorbar(pc, ax=ax, shrink=shrink, extend=extend, orientation=orientation, pad=0.01 if orientation == "horizontal" else 0.05); cb.set_label(label, fontsize=fontsize); cb.ax.tick_params(labelsize=fontsize - 2)
    ax.set_title(title, fontsize=fontsize); ax.set_aspect("equal"); ax.set_axis_off()
    return cb

def class_map(ax, classes, categories, colours, title, grid=None, shapes=None, fontsize=13, shrink=0.4):
    """Map of a categorical series indexed by spatial unit: one colour per category, labelled on the colourbar."""
    codes = classes.map({c: i for i, c in enumerate(categories)}).astype(float)
    cb = area_map(ax, codes, ListedColormap(colours), title, "", grid=grid, shapes=shapes, fontsize=fontsize, norm=BoundaryNorm(np.arange(-0.5, len(categories)), len(categories)), shrink=shrink)
    cb.set_ticks(range(len(categories))); cb.set_ticklabels(categories)

def change_maps(axs, s, label, cmap, delta_label, base="1990-2020", fut="2050-2080", q=100, gamma=None, shared=True, n=None,
                change_title="Change", pct_label="% change", pct_threshold=0.05, grid=None, shapes=None, fontsize=13):
    """Before | after | change on a row of axes, with a 4th axis adding % change (only where the baseline > pct_threshold).
    s has base and fut columns; q < 100 caps the colour scale at that percentile; shared=False gives each epoch its own
    scale; n (per-epoch totals) is added to the titles. grid (blocks) or shapes (regions, catchments) go to area_map, and so does fontsize."""
    def limits(vals): vals = np.asarray(vals.dropna()); return (np.nanmin(vals) if gamma is not None else 0), np.nanpercentile(vals, q)
    lims = {ep: limits(pd.concat([s[base], s[fut]]) if shared else s[ep]) for ep in (base, fut)}
    for ax, ep in zip(axs[:2], (base, fut)):
        area_map(ax, s[ep], cmap, ep + (f"\n(n={n[ep]:,.0f})" if n is not None else ""), label, *lims[ep], gamma=gamma, extend="max" if q < 100 else "neither", grid=grid, shapes=shapes, fontsize=fontsize)
    diff = s[fut] - s[base]
    area_map(axs[2], diff, "RdBu_r", change_title, delta_label, vmax=diff.abs().quantile(0.98), diverging=True, extend="both", grid=grid, shapes=shapes, fontsize=fontsize)
    if len(axs) > 3:
        pct = (100 * diff / s[base]).where(s[base] > pct_threshold)
        area_map(axs[3], pct, "RdBu_r", "Relative change (%)", pct_label, vmax=np.nanpercentile(np.abs(pct.dropna()), 98), diverging=True, extend="both", grid=grid, shapes=shapes, fontsize=fontsize)

def change_panels(panels, ncols=2, figsize=(7, 8.2), fontsize=9, grid=None, shapes=None):
    """Compact figure of change maps for a paper: one map per panel, a horizontal colour bar under each, and the letters (a), (b), ...
    panels: one (series, title, colour-bar label, vmin, vmax) per panel, in reading order. The colours are diverging, white at 0;
    vmin can be closer to 0 than vmax (e.g. -100 for a % change, which cannot be lower), so that each side uses all its colours.
    grid (blocks) or shapes (regions, catchments) go to area_map. Returns the figure."""
    nrows = -(-len(panels) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained", squeeze=False)
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02, wspace=0.02)
    for ax, letter, (s, title, label, vmin, vmax) in zip(axs.flat, "abcdefghij", panels):
        lo, hi = s.min() < vmin, s.max() > vmax
        cb = area_map(ax, s, "RdBu_r", "", label, grid=grid, shapes=shapes, fontsize=fontsize, norm=TwoSlopeNorm(0, vmin, vmax), shrink=0.8, orientation="horizontal",
                      extend="both" if lo and hi else "min" if lo else "max" if hi else "neither")
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=fontsize + 1)
    for ax in axs.flat[len(panels):]:
        ax.set_axis_off()
    return fig

def section_figure(sections, ncols, figsize, title_size=22, subtitle_size=11, header_height=0.22, **gridspec_kw):
    """Figure with a heading band (title, grey subtitle) above each section's rows of axes. sections: (title, subtitle, n_rows).
    Returns the figure and an iterator giving one row of ncols axes per call to next()."""
    heights = [h for _, _, n_rows in sections for h in [header_height] + [1] * n_rows]
    fig = plt.figure(figsize=figsize); gs = fig.add_gridspec(len(heights), ncols, height_ratios=heights, **{"hspace": 0.40, "wspace": 0.25, **gridspec_kw})
    rows, r = [], 0
    for title, subtitle, n_rows in sections:
        h = fig.add_subplot(gs[r, :]); h.axis("off")
        h.text(0.5, 0.72 if subtitle else 0.5, title, ha="center", va="center", fontsize=title_size, fontweight="bold")
        if subtitle: h.text(0.5, 0.15, subtitle, ha="center", va="center", fontsize=subtitle_size, color="0.35")
        rows += [[fig.add_subplot(gs[r + 1 + i, j]) for j in range(ncols)] for i in range(n_rows)]; r += n_rows + 1
    return fig, iter(rows)



# Colour-blind friendly palette of the 7 landscape clusters (Okabe-Ito), as in 2_ProcessEvents/6.ClusterAnalysis: keep the two the same
CLUSTER_COLOURS = {0: "#0072B2", 1: "#E69F00", 2: "#009E73", 3: "#CC79A7", 4: "#D55E00", 5: "#56B4E9", 6: "#7A7A7A"}

# Colours of the five groups of flood drivers, the same in every paper figure (methods diagram, SHAP importance, ...)
DRIVER_COLOURS = {"Rainfall magnitude": "#2166AC", "Rainfall timing": "#C51B7D", "Soil state": "#1B7837",
                  "Soil properties": "#8C510A", "Terrain and land cover": "#762A83"}
EXPLAIN_COLOUR = "#E66101"   # the model-explanation path (SHAP) in the methods diagram

# Width of the text of the paper (A4, 2.5 cm margins), in inches. Make a paper figure at about the width at which it is printed,
# so that LaTeX does not shrink it (and its text): e.g. figsize=(PAPER_WIDTH, ...) for a full-width figure
PAPER_WIDTH = 6.3

# Font sizes of a paper figure made at its printed size: use with plt.rc_context(PAPER_RC)
PAPER_RC = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
            "legend.title_fontsize": 8, "figure.titlesize": 9}

# Readable names of the event columns, for the axis labels, legends and tick labels of the figures. Use var_label(column)
VARIABLE_LABELS = {
    # Rainfall magnitude and timing
    "rainpeak_peak_value": "Peak rainfall intensity (mm h$^{-1}$)", "rainpeak_total_precip": "Total event rainfall (mm)", "total_acc": "Total event rainfall (mm)",
    "max_2h": "Maximum 2 h rainfall", "max_3h": "Maximum 3 h rainfall", "max_6h": "Maximum 6 h rainfall", "max_12h": "Maximum 12 h rainfall", "max_16h": "Maximum 16 h rainfall",
    "d50": "D50 (% of the event)", "peak_position_ratio": "Peak position (0 = start, 1 = end)", "loading_index": "Loading index",
    "gini": "Gini coefficient of the rainfall", "time_based_std": "Temporal spread of the rainfall", "dry_ratio": "Share of dry hours",
    "max_quartile_index": "Wettest quarter of the event", "cluster_n_cells_t50": "Storm footprint (50 %)", "cluster_n_cells_t80": "Storm footprint (80 %)",
    # Soil and landscape
    "rainpeak_sm_day_before_onset": "Soil moisture before the event", "fumax_at_peak": "Soil water-storing capacity (FUmax)",
    "hc_at_peak": "Saturated hydraulic conductivity (Ks)", "peak_cell_slope_avg": "Mean slope", "peak_cell_slope_max": "Maximum slope",
    "peak_cell_elev_avg": "Mean elevation", "peak_cell_elev_min": "Minimum elevation", "peak_cell_urban_prop": "Urban fraction",
    # Outcome, checks and groupings
    "prop_floodable_area_flooded": "Flooding (% of the floodable area)", "random_variable": "Random variable (check)",
    "cluster": "Cluster", **{f"cluster_{k}": "Cluster" for k in range(2, 11)}, "region": "Region", "geo_region": "Region", "epoch": "Epoch", "period": "Period", "season": "Season"}

def var_label(column, units=True):
    """Readable name of an event column (VARIABLE_LABELS), or the column itself. units=False drops the part in brackets."""
    label = VARIABLE_LABELS.get(column, column)
    return label.split(" (")[0] if not units else label

def plot_flood_curves(t, lines, order=None, panel_order=None, panels=None, x="intensity_bin", ylabel="Mean flooding", errors=True,
                      national=None, ncols=3, title=None, legend=None, colours=None, panel_format="{}", panel_height=3.6, width=None, legend_loc=None):
    """Draw a flood_curves table: one line per `lines` group against the x bins, one panel per `panels` group.
    national: a flood_curves table without panels, drawn as a wide panel on top (as the old national-and-regional figure).
    legend: the legend title (default: the lines column). colours: a dict group -> colour (default: viridis), e.g. CLUSTER_COLOURS.
    panel_format: format of the panel titles, e.g. "Cluster {:.0f}". panel_height: height of each row of panels (inches).
    width: width of the figure (inches; default 5 per panel column, or 8 for one panel). For a paper figure, use the printed width,
    so that the text is not shrunk. legend_loc: with one panel, put the legend inside the plot at this place (e.g. "upper left").
    The default puts it to the right of the plot."""
    order = order or list(t.index.get_level_values(lines).unique())
    colours = colours or dict(zip(order, plt.cm.viridis(np.linspace(0, 0.9, len(order)))))
    groups = [None] if panels is None else (panel_order or list(t.index.get_level_values(panels).unique()))

    def draw(ax, sub, name):
        for g in order:
            if g not in sub.index.get_level_values(lines): continue
            c = sub.xs(g, level=lines)
            ax.plot(c.index.astype(str), c["mean"], marker="o", lw=3, ms=5, color=colours[g], label=g)
            if errors: ax.fill_between(c.index.astype(str), c["mean"] - 1.96 * c["sem"], c["mean"] + 1.96 * c["sem"], color=colours[g], alpha=0.15, lw=0)
        ax.set_title(name); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25); ax.tick_params(axis="x", rotation=45)

    # Layout: an optional wide national panel on top, then the panel groups in rows of ncols
    nrows = int(np.ceil(len(groups) / ncols)) if panels else 1
    top = national is not None
    height = panel_height * nrows + 4 * top
    fig = plt.figure(figsize=(width or (5 * min(ncols, len(groups)) if panels else 8), height))
    # Keep a fixed 1.3 inch strip at the top for the title and the legend
    gs = gridspec.GridSpec(nrows + top, min(ncols, len(groups)), height_ratios=[1.6] * top + [1] * nrows, hspace=0.6, wspace=0.25,
                           top=1 - 1.3 / height if (panels or top) else 0.85)
    axes = []
    if top: axes.append(fig.add_subplot(gs[0, :])); draw(axes[-1], national, "All events")
    for k, g in enumerate(groups):
        r, c = divmod(k, ncols)
        axes.append(fig.add_subplot(gs[r + top, c], sharey=axes[-1] if (axes and not top) else None))
        draw(axes[-1], t if g is None else t.xs(g, level=panels), title if g is None else panel_format.format(g))
    for ax in axes:
        ax.set_xlabel({"intensity_bin": "Peak rainfall intensity (mm/hr)", "loading_bin": "D50 (% of the event)"}.get(x, x))
    axes[0 if top else 0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    # One panel: legend to the right of the plot. Several panels: one legend across the top
    if panels or top: fig.legend(handles, labels, title=legend or lines, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.45 / height), ncol=min(len(order), 7), frameon=False)
    elif legend_loc: axes[0].legend(handles, labels, title=legend or lines, loc=legend_loc, ncol=2, frameon=False, fontsize="small", title_fontsize="small")
    else: axes[0].legend(handles, labels, title=legend or lines, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    if title and (panels or top): fig.suptitle(title, y=1 - 0.1 / height)
    return fig

def plot_trend_grid(ax, trends, by, order=None, x="intensity_bin", label="Trend per period step"):
    """Heatmap of period_trends slopes: rows `by` groups, columns x bins, * where p < 0.05."""
    slope = trends.pivot(index=by, columns=x, values="slope"); p = trends.pivot(index=by, columns=x, values="p_value")
    if order: slope, p = slope.reindex([o for o in order if o in slope.index]), p.reindex([o for o in order if o in p.index])
    vmax = np.nanmax(np.abs(slope.to_numpy()))
    im = ax.imshow(slope.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i, j in zip(*np.where(p.to_numpy() < 0.05)):
        ax.text(j, i, "*", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_xticks(range(slope.shape[1])); ax.set_xticklabels(slope.columns.astype(str), rotation=45)
    ax.set_yticks(range(slope.shape[0])); ax.set_yticklabels(slope.index.astype(str))
    plt.colorbar(im, ax=ax, label=label); ax.set_title("Trend across the three periods (* = p < 0.05)")

def plot_trend_forest(ax, trends, by, xbin, x="intensity_bin", label="Trend per period step"):
    """Slope and 95% interval of each `by` group in one x bin, sorted; red where p < 0.05."""
    sub = trends[trends[x].astype(str) == str(xbin)].sort_values("slope").reset_index(drop=True)
    for i, r in sub.iterrows():
        ax.errorbar(r.slope, i, xerr=1.96 * r.se, fmt="o", capsize=3, color="crimson" if r.p_value < 0.05 else "grey")
    ax.axvline(0, color="k", lw=0.8, ls="--"); ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub[by].astype(str))
    ax.set_xlabel(label); ax.set_title(f"Intensity bin {xbin} mm/hr")




# ----------------------------------------------------------------
# Group comparisons of two epochs (3_FutureRisk/FutureRiskByGroup)
# ----------------------------------------------------------------

EPOCH_STYLES = {"1990-2020": dict(ls="-", lw=3.5, alpha=0.4), "2050-2080": dict(ls="--", lw=1.8, alpha=1)}

def plot_exceedance(df, col, by, groups, colours, mode="annual", years=None, xlabel=None, title=None, name=str, ncols=7):
    """Exceedance curve of `col` in each group (one panel per group), baseline solid and future dashed.
    mode "annual": events per year above each value (years = {epoch: ensemble-years}); "conditional": share of the events above each value."""
    nrows = int(np.ceil(len(groups) / ncols)); ncols = min(ncols, len(groups))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols + 1, 2.6 * nrows + 0.8), sharex=True, sharey=True, squeeze=False)
    for ax, g in zip(axes.flat, groups):
        n = {}
        for ep, style in EPOCH_STYLES.items():
            v = np.sort(df.loc[(df[by] == g) & (df.epoch == ep), col].dropna().to_numpy())
            n[ep] = len(v)
            if not len(v): continue
            y = (len(v) - np.arange(len(v))) / (len(v) if mode == "conditional" else years[ep])
            ax.plot(v, y, color=colours[g], **style)
        ax.set_yscale("log"); ax.set_title(name(g), fontsize=10)
        if n["1990-2020"]: ax.text(0.97, 0.95, f"events {100 * (n['2050-2080'] / n['1990-2020'] - 1):+.0f}%", transform=ax.transAxes, ha="right", va="top", fontsize=8)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    fig.supxlabel(xlabel or col)
    fig.supylabel("Events per year above the value" if mode == "annual" else "Share of events above the value")
    fig.legend(handles=[Line2D([0], [0], color="k", **st, label=ep) for ep, st in EPOCH_STYLES.items()], loc="upper right", frameon=False)
    if title: fig.suptitle(title)
    plt.tight_layout(); plt.show()

def plot_ecdf(df, col, by, groups, colours, xlabel=None, name=str, ncols=7):
    """Cumulative distribution of `col` in each group (one panel per group), baseline solid and future dashed, medians as thin lines."""
    nrows = int(np.ceil(len(groups) / ncols)); ncols = min(ncols, len(groups))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols + 1, 2.4 * nrows + 0.8), sharex=True, sharey=True, squeeze=False)
    for ax, g in zip(axes.flat, groups):
        for ep, style in EPOCH_STYLES.items():
            v = np.sort(df.loc[(df[by] == g) & (df.epoch == ep), col].dropna().to_numpy())
            if not len(v): continue
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=colours[g], **style)
            ax.axvline(np.median(v), color=colours[g], ls=style["ls"], lw=0.8, alpha=0.5)
        ax.set_title(name(g), fontsize=10); ax.grid(alpha=0.2); ax.set_ylim(0, 1)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    fig.supxlabel(xlabel or col); fig.supylabel("Cumulative share of events")
    fig.legend(handles=[Line2D([0], [0], color="k", **st, label=ep) for ep, st in EPOCH_STYLES.items()], loc="upper right", frameon=False)
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------
# Forest plot of the slopes of stats.group_slopes: absolute and relative effect side by side
# ----------------------------------------------------------------

def plot_group_slopes(absolute, relative, colours=None, xlabels=("Absolute effect", "% more flooding"), title=None, titles=("Absolute effect", "Relative effect"),
                      figsize=None):
    """Panels with the slope and 95% interval of each group: absolute and relative, or only relative when absolute is None (the paper uses
    % only). colours: one colour per row (default dark grey). figsize: default 11 inches wide (one panel: 6); for a paper figure,
    (PAPER_WIDTH, ...) with plt.rc_context(PAPER_RC)."""
    panels = [(t, xl, pt) for t, xl, pt in zip((absolute, relative), xlabels, titles) if t is not None]
    n = len(panels[0][0]); colours = colours or ["#333333"] * n
    fig, axes = plt.subplots(1, len(panels), figsize=figsize or (11 if len(panels) == 2 else 6, 0.45 * n + 1.8), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (t, xl, pt) in zip(axes, panels):
        for i, (lab, r) in enumerate(t.iterrows()):
            ax.plot([r.lo, r.hi], [i, i], color=colours[i], lw=2.5); ax.scatter(r.slope, i, s=60, color=colours[i], zorder=3)
        ax.axvline(0, c="k", lw=0.8); ax.set_xlabel(xl)
        if pt: ax.set_title(pt)
    axes[0].set_yticks(range(n)); axes[0].set_yticklabels(panels[0][0].index); axes[0].invert_yaxis()
    if title: fig.suptitle(title, y=1.02)
    plt.tight_layout()
    return fig
