import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, PowerNorm, ListedColormap, BoundaryNorm
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
from scipy.stats import linregress

# ── Time series ──────────────────────────────────────────────────────────────────
def make_subplot(axs, variable, y_label, title, trend_rounding, trend_unit, legend=True, legend_fontsize=14):
    """Annual series (index = year) with 10-year rolling mean and linear trend."""
    slope, intercept, r_value, p_value, std_err = linregress(variable.index, variable.values)
    trend = intercept + slope * variable.index
    p_value = '<0.05' if p_value < 0.05 else f"{p_value:.2f}"
    rolling_variable = variable.rolling(window=10, center=True, min_periods=5).mean()
    axs.plot(variable.index, variable.values, marker="o", label="Annual mean", linewidth=3, markersize=3, color='royalblue')
    axs.plot(rolling_variable.index, rolling_variable.values, label="10 year rolling mean", linewidth=3, color='darkorange')
    axs.plot(variable.index, trend, linestyle="--", label=f"Trend ({round(slope, trend_rounding)} {trend_unit}, \n p={p_value})", color="green")
    axs.set_ylabel(y_label, fontsize=20); axs.set_title(title, fontsize=20)
    if legend: axs.legend(fontsize=legend_fontsize)
    axs.tick_params(axis='both', which='major', labelsize=12)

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

def plot_all_with_regions(rainfall_events_all_df, variable, title, regions):
    """make_plots for all of GB (top row) and then each region."""
    fig = plt.figure(figsize=(13, 12))
    gs = fig.add_gridspec(1 + int(np.ceil(13 / 4)), 4)
    make_plots(variable, rainfall_events_all_df, [fig.add_subplot(gs[0, :])], 0, "All")
    for row_num, region in enumerate(regions):
        ax = fig.add_subplot(gs[row_num // 4 + 1, row_num % 4])
        make_plots(variable, rainfall_events_all_df[rainfall_events_all_df["geo_region"] == region], [ax], 0, region)
    fig.suptitle(title); fig.tight_layout()

# ── Maps / spatial change ────────────────────────────────────────────────────────
def make_spatial_change_plot(summary_gdf, variable, title, unit, timeperiod1, timeperiod2, cmap="YlOrRd", show_change=True,
                             title_size=15, cbar_label_size=None, cbar_tick_size=None, shrink=0.7):
    """Maps of {variable}_{timeperiod1} and {variable}_{timeperiod2} on a shared colour scale, plus their difference (show_change).
    Colour-bar font sizes default to matplotlib's own."""
    var1, var2, change = f"{variable}_{timeperiod1}", f"{variable}_{timeperiod2}", f"{variable}_change"
    fig, axes = plt.subplots(1, 3 if show_change else 2, figsize=(15 if show_change else 10, 6))
    vmin, vmax = min(summary_gdf[var1].min(), summary_gdf[var2].min()), max(summary_gdf[var1].max(), summary_gdf[var2].max())
    def style(ax, ttl):
        ax.set_title(ttl, fontsize=title_size); ax.set_axis_off(); cb = fig.axes[-1]
        if cbar_tick_size: cb.tick_params(labelsize=cbar_tick_size)
        if cbar_label_size: cb.yaxis.label.set_size(cbar_label_size)
    for ax, var, period in zip(axes, [var1, var2], [timeperiod1, timeperiod2]):
        summary_gdf.plot(column=var, ax=ax, cmap=cmap, edgecolor="black", linewidth=0.5, legend=True, vmin=vmin, vmax=vmax, legend_kwds={"shrink": shrink, "label": unit})
        style(ax, f"{title}\n{period}")
    if show_change:
        summary_gdf[change] = summary_gdf[var2] - summary_gdf[var1]; lim = summary_gdf[change].abs().max()
        summary_gdf.plot(column=change, ax=axes[2], cmap="RdBu_r", edgecolor="black", linewidth=0.5, legend=True, vmin=-lim, vmax=lim,
                         legend_kwds={"shrink": shrink, "label": f"Change in {unit}"})
        style(axes[2], f"Change\n{timeperiod2} − {timeperiod1}")
    fig.tight_layout()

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

def area_map(ax, s, cmap, title, label, vmin=None, vmax=None, gamma=None, diverging=False, extend="neither", grid=None, shapes=None, fontsize=13, norm=None, shrink=0.95):
    """One map of a series indexed by spatial unit (spatial.area_stats). Blocks (gx, gy) are drawn as a grid: grid (spatial.block_grid) gives
    every panel the same extent and outlines the blocks. With shapes (spatial.area_shapes) the units are polygons, light grey where empty.
    norm overrides the colour scale; shrink sets the colourbar length. Returns the colourbar."""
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
    cb = plt.colorbar(pc, ax=ax, shrink=shrink, extend=extend); cb.set_label(label, fontsize=fontsize); cb.ax.tick_params(labelsize=fontsize - 2)
    ax.set_title(title, fontsize=fontsize); ax.set_aspect("equal"); ax.set_axis_off()
    return cb

def class_map(ax, classes, categories, colours, title, grid=None, shapes=None, fontsize=13, shrink=0.4):
    """Map of a categorical series indexed by spatial unit: one colour per category, labelled on the colourbar."""
    codes = classes.map({c: i for i, c in enumerate(categories)}).astype(float)
    cb = area_map(ax, codes, ListedColormap(colours), title, "", grid=grid, shapes=shapes, fontsize=fontsize, norm=BoundaryNorm(np.arange(-0.5, len(categories)), len(categories)), shrink=shrink)
    cb.set_ticks(range(len(categories))); cb.set_ticklabels(categories)

def change_maps(axs, s, label, cmap, delta_label, base="1990-2020", fut="2050-2080", q=100, gamma=None, shared=True, n=None,
                change_title="Change", pct_label="% change", pct_threshold=0.05, grid=None, shapes=None):
    """Before | after | change on a row of axes, with a 4th axis adding % change (only where the baseline > pct_threshold).
    s has base and fut columns; q < 100 caps the colour scale at that percentile; shared=False gives each epoch its own
    scale; n (per-epoch totals) is added to the titles. grid (blocks) or shapes (regions, catchments) go to area_map."""
    def limits(vals): vals = np.asarray(vals.dropna()); return (np.nanmin(vals) if gamma is not None else 0), np.nanpercentile(vals, q)
    lims = {ep: limits(pd.concat([s[base], s[fut]]) if shared else s[ep]) for ep in (base, fut)}
    for ax, ep in zip(axs[:2], (base, fut)):
        area_map(ax, s[ep], cmap, ep + (f"\n(n={n[ep]:,.0f})" if n is not None else ""), label, *lims[ep], gamma=gamma, extend="max" if q < 100 else "neither", grid=grid, shapes=shapes)
    diff = s[fut] - s[base]
    area_map(axs[2], diff, "RdBu_r", change_title, delta_label, vmax=diff.abs().quantile(0.98), diverging=True, extend="both", grid=grid, shapes=shapes)
    if len(axs) > 3:
        pct = (100 * diff / s[base]).where(s[base] > pct_threshold)
        area_map(axs[3], pct, "RdBu_r", "Relative change (%)", pct_label, vmax=np.nanpercentile(np.abs(pct.dropna()), 98), diverging=True, extend="both", grid=grid, shapes=shapes)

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

def make_HC_change_plot(summary_HC, variable, title):
    """2x2 grid of hydraulic-conductivity classes A-D coloured by {variable}, for 1990-2020 and 2050-2080."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 6))
    hc_layout = {"A": (0, 0), "B": (0, 1), "C": (1, 0), "D": (1, 1)}
    columns = [(f"{variable}_1990_2020", "1990–2020"), (f"{variable}_2050_2080", "2050–2080")]
    cmap = plt.cm.YlOrRd
    for ax, (column, period) in zip(axes, columns):
        norm = Normalize(vmin=summary_HC[column].min(), vmax=summary_HC[column].max())  # own colour scale per period
        for _, row in summary_HC.iterrows():
            hc = row["HC_status"]
            if hc not in hc_layout: continue
            r, c = hc_layout[hc]; x, y = c, 1 - r
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=cmap(norm(row[column])), edgecolor="black", linewidth=1.5))
            ax.text(x + 0.5, y + 0.5, hc, ha="center", va="center", fontsize=22, fontweight="bold")
        ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{title}\n{period}", fontsize=18)
        sm = ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=12)
    fig.tight_layout()
    return fig, axes

# ── Flooding by intensity ────────────────────────────────────────────────────────
def plot_depth_by_intensity_for_timeslices(df, region_order=None):
    """Mean 10 cm flooded area per intensity bin, one panel per region, one line per period."""
    region_order = sorted(df["geo_region"].dropna().unique()) if region_order is None else region_order
    binned = df.groupby(["geo_region", "period", "intensity_bin"], observed=True)["rainpeak_10cm_area"].agg(["mean", "median", "count"]).reset_index()
    timeperiod_colors = dict(zip(reversed(np.unique(df['period'])), plt.cm.plasma(np.linspace(0, 1, 3))))
    fig, axes = plt.subplots(5, 3, figsize=(12, 15), sharex=True, sharey=False); axes = axes.flatten()
    for ax, region in zip(axes, region_order):
        for period, group in binned[binned["geo_region"] == region].groupby("period", observed=False):
            ax.plot(group["intensity_bin"].astype(str), group["mean"], marker="o", label=period, color=timeperiod_colors[period])
        ax.set_ylabel("Mean 10cm area"); ax.set_title(region); ax.legend(); ax.tick_params(labelrotation=45)
    for j in range(len(region_order), 5 * 3): axes[j].axis("off")
    fig.suptitle("Changes to Mean per-event flooded area across intensity bins in the future climate"); fig.tight_layout()

# Colour-blind friendly palette of the 7 landscape clusters (Okabe-Ito), as in ProcessEvents/6.ClusterAnalysis: keep the two the same
CLUSTER_COLOURS = {0: "#0072B2", 1: "#E69F00", 2: "#009E73", 3: "#CC79A7", 4: "#D55E00", 5: "#56B4E9", 6: "#7A7A7A"}

def plot_flood_curves(t, lines, order=None, panel_order=None, panels=None, x="intensity_bin", ylabel="Mean flooding", errors=True,
                      national=None, ncols=3, title=None, legend=None, colours=None, panel_format="{}"):
    """Draw a flood_curves table: one line per `lines` group against the x bins, one panel per `panels` group.
    national: a flood_curves table without panels, drawn as a wide panel on top (as the old national-and-regional figure).
    legend: the legend title (default: the lines column). colours: a dict group -> colour (default: viridis), e.g. CLUSTER_COLOURS.
    panel_format: format of the panel titles, e.g. "Cluster {:.0f}"."""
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
    height = 3.6 * nrows + 4 * top
    fig = plt.figure(figsize=(5 * min(ncols, len(groups)) if panels else 8, height))
    # Keep a fixed 1.3 inch strip at the top for the title and the legend
    gs = gridspec.GridSpec(nrows + top, min(ncols, len(groups)), height_ratios=[1.6] * top + [1] * nrows, hspace=0.6, wspace=0.25,
                           top=1 - 1.3 / height if (panels or top) else 0.85)
    axes = []
    if top: axes.append(fig.add_subplot(gs[0, :])); draw(axes[-1], national, "All events")
    for k, g in enumerate(groups):
        r, c = divmod(k, ncols)
        axes.append(fig.add_subplot(gs[r + top, c], sharey=axes[-1] if (axes and not top) else None))
        draw(axes[-1], t if g is None else t.xs(g, level=panels), title if g is None else panel_format.format(g))
    for ax in axes: ax.set_xlabel("Peak rainfall intensity (mm/hr)" if x == "intensity_bin" else x)
    axes[0 if top else 0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    # One panel: legend to the right of the plot. Several panels: one legend across the top
    if panels or top: fig.legend(handles, labels, title=legend or lines, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.45 / height), ncol=min(len(order), 7), frameon=False)
    else: axes[0].legend(handles, labels, title=legend or lines, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    if title and (panels or top): fig.suptitle(title, y=1 - 0.1 / height)
    return fig

def plot_trend_grid(ax, trends, by, order=None, x="intensity_bin", label="Trend per period step"):
    """Heatmap of period_trends slopes: rows `by` groups, columns x bins, * where p < 0.05."""
    slope = trends.pivot(index=by, columns=x, values="slope"); p = trends.pivot(index=by, columns=x, values="p_value")
    if order: slope, p = slope.reindex([o for o in order if o in slope.index]), p.reindex([o for o in order if o in p.index])
    vmax = np.nanmax(np.abs(slope.to_numpy()))
    im = ax.imshow(slope.to_numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i, j in zip(*np.where(p.to_numpy() < 0.05)): ax.text(j, i, "*", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.set_xticks(range(slope.shape[1])); ax.set_xticklabels(slope.columns.astype(str), rotation=45)
    ax.set_yticks(range(slope.shape[0])); ax.set_yticklabels(slope.index.astype(str))
    plt.colorbar(im, ax=ax, label=label); ax.set_title("Trend across the three periods (* = p < 0.05)")

def plot_trend_forest(ax, trends, by, xbin, x="intensity_bin", label="Trend per period step"):
    """Slope and 95% interval of each `by` group in one x bin, sorted; red where p < 0.05."""
    sub = trends[trends[x].astype(str) == str(xbin)].sort_values("slope").reset_index(drop=True)
    for i, r in sub.iterrows(): ax.errorbar(r.slope, i, xerr=1.96 * r.se, fmt="o", capsize=3, color="crimson" if r.p_value < 0.05 else "grey")
    ax.axvline(0, color="k", lw=0.8, ls="--"); ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub[by].astype(str))
    ax.set_xlabel(label); ax.set_title(f"Intensity bin {xbin} mm/hr")

def plot_rainfall_exceedance(df, col_to_plot, cluster_col, clusters, cluster_colors, epochs=("1990-2020", "2050-2080"),
                             mode="annual", exposure_years=None, figsize=None, xlim=None, title=None):
    """Rainfall intensity exceedance curves by cluster, comparing two epochs.
    mode='annual': events/year (needs exposure_years = {epoch: ensemble-years}); 'conditional': P(exceed | event)."""
    if mode not in ["annual", "conditional"]: raise ValueError("mode must be 'annual' or 'conditional'")
    if mode == "annual" and exposure_years is None: raise ValueError("Provide exposure_years for annual frequency")
    fig, axes = plt.subplots(1, len(clusters), figsize=figsize or (14, 3), sharey=True); axes = np.atleast_1d(axes)
    styles = {epochs[0]: ("-", 4, 0.35), epochs[1]: ("--", 1.8, 1)}
    for ax, (cluster, color) in zip(axes, zip(clusters, cluster_colors)):
        epoch_vals = {ep: df.loc[(df[cluster_col] == cluster) & (df["epoch"] == ep), col_to_plot].dropna().to_numpy() for ep in epochs}
        n_baseline, n_future = len(epoch_vals[epochs[0]]), len(epoch_vals[epochs[1]])
        pct_change = (n_future - n_baseline) / n_baseline * 100 if n_baseline > 0 else np.nan
        for ep in epochs:
            vals = epoch_vals[ep]
            if len(vals) == 0: continue
            x = np.sort(np.unique(vals))
            count_exceed = np.array([np.count_nonzero(vals >= threshold) for threshold in x])
            y = count_exceed / len(vals) if mode == "conditional" else count_exceed / exposure_years[ep]
            ls, lw, alpha = styles[ep]
            label = f"{ep} (n={len(vals)})" if ep == epochs[0] else f"{ep} (n={len(vals)}, \n +{(n_future - n_baseline)} or {pct_change:+.0f}%)"
            ax.plot(x, y, ls=ls, lw=lw, alpha=alpha, color=color, label=label)
        ax.set_yscale("log"); ax.set_title(f"Cluster {cluster}")
        ax.legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False)
    fig.supxlabel("Peak rainfall intensity (mm/hr)")
    fig.supylabel("Probability of exceedance\n(conditional on event > 30 mm/hr)" if mode == "conditional" else "Annual exceedance frequency \n (events/year)")
    if title is not None: fig.suptitle(title, y=1.05)
    for ax in axes[len(clusters):]: ax.set_visible(False)
    plt.tight_layout(); plt.show()

# ── Scatter ──────────────────────────────────────────────────────────────────────
def plot_with_best_fit_line(results_df, ax, col1, col2, label1, label2, title):
    """Scatter col1 vs col2 coloured by fu_at_peak_old_mm, with least-squares line and R²."""
    x, y = results_df[col1], results_df[col2]
    sc = ax.scatter(x, y, c=results_df["fu_at_peak_old_mm"], cmap='YlGnBu')
    m, b = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (m * x + b)) ** 2) / np.sum((y - np.mean(y)) ** 2)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, m * x_line + b, color='black')
    ax.text(0.05, 0.95, f'$R^2 = {r2:.2f}$', transform=ax.transAxes, verticalalignment='top')
    ax.set_xlabel(label1); ax.set_ylabel(label2); ax.set_title(title)
    return sc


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
    for ax in list(axes.flat)[len(groups):]: ax.set_visible(False)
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
    for ax in list(axes.flat)[len(groups):]: ax.set_visible(False)
    fig.supxlabel(xlabel or col); fig.supylabel("Cumulative share of events")
    fig.legend(handles=[Line2D([0], [0], color="k", **st, label=ep) for ep, st in EPOCH_STYLES.items()], loc="upper right", frameon=False)
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------
# Forest plot of the slopes of stats.group_slopes: absolute and relative effect side by side
# ----------------------------------------------------------------

def plot_group_slopes(absolute, relative, colours=None, xlabels=("Absolute effect", "% more flooding"), title=None):
    """Two panels with the slope and 95% interval of each group. colours: one colour per row (default dark grey)."""
    colours = colours or ["#333333"] * len(absolute)
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(absolute) + 1.8), sharey=True)
    for ax, t, xl, panel in zip(axes, (absolute, relative), xlabels, ("Absolute effect", "Relative effect")):
        for i, (lab, r) in enumerate(t.iterrows()):
            ax.plot([r.lo, r.hi], [i, i], color=colours[i], lw=2.5); ax.scatter(r.slope, i, s=60, color=colours[i], zorder=3)
        ax.axvline(0, c="k", lw=0.8); ax.set_xlabel(xl); ax.set_title(panel)
    axes[0].set_yticks(range(len(absolute))); axes[0].set_yticklabels(absolute.index); axes[0].invert_yaxis()
    if title: fig.suptitle(title, y=1.02)
    plt.tight_layout()
    return fig
