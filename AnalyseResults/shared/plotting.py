import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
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
def make_spatial_change_plot(summary_gdf, variable, title, unit, timeperiod1, timeperiod2):
    """Side-by-side maps of {variable}_{timeperiod1} and {variable}_{timeperiod2}."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 6)); axes = axes.flatten()
    for ax, period in zip(axes, [timeperiod1, timeperiod2]):
        summary_gdf.plot(column=f"{variable}_{period}", ax=ax, cmap="YlOrRd", edgecolor="black", linewidth=0.5, legend=True, legend_kwds={"label": "n"})
        cbar = ax.get_figure().axes[-1]; cbar.tick_params(labelsize=15); cbar.set_ylabel(unit, fontsize=14)
        ax.set_title(f"{title} \n{period}", fontsize=18); ax.set_axis_off()
    fig.tight_layout()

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

def national_and_regional_plot(df, region_col, region_list, value_col, group_col, group_values):
    """Mean value_col per intensity bin, one line per group, for GB (top) and each region."""
    color_map = dict(zip(group_values, plt.cm.viridis(np.linspace(0, 1, len(group_values)))))
    def _plot(ax, sub, title):
        summary = sub.groupby([group_col, "intensity_bin"], observed=True)[value_col].mean().unstack()
        for g in group_values:
            if g in summary.index: ax.plot(summary.columns, summary.loc[g], marker="o", linewidth=4, markersize=5, color=color_map[g], label=g)
        ax.set_title(title, fontsize=20); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=0.25)
    fig = plt.figure(figsize=(14, 14))
    nrows = int(np.ceil(len(region_list) / 3)) + 1
    gs = gridspec.GridSpec(nrows, 3, height_ratios=[2] + [1] * (nrows - 1), hspace=0.5, wspace=0.3)
    ax_national = fig.add_subplot(gs[0, :]); _plot(ax_national, df, "National")
    for i, region in enumerate(region_list):
        row, col = divmod(i, 3)
        _plot(fig.add_subplot(gs[row + 1, col], sharex=ax_national), df[df[region_col] == region], region)
    handles, labels = ax_national.get_legend_handles_labels()
    fig.legend(handles, labels, title=group_col.title(), loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=len(group_values))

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
