import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.preprocessing import StandardScaler

cities_df = pd.DataFrame([
    ('Aberdeen', 'Scotland', 57.1497, -2.0943),
    ('Belfast', 'Northern Ireland', 54.5973, -5.9301),
    ('Birmingham', 'England', 52.4862, -1.8904),
    ('Bradford', 'England', 53.7950, -1.7594),
    ('Brighton', 'England', 50.8225, -0.1372),
    ('Bristol', 'England', 51.4545, -2.5879),
    ('Cambridge', 'England', 52.2053, 0.1218),
    ('Cardiff', 'Wales', 51.4816, -3.1791),
    ('Coventry', 'England', 52.4068, -1.5197),
    ('Derby', 'England', 52.9225, -1.4746),
    ('Dundee', 'Scotland', 56.4620, -2.9707),
    ('Edinburgh', 'Scotland', 55.9533, -3.1883),
    ('Exeter', 'England', 50.7184, -3.5339),
    ('Glasgow', 'Scotland', 55.8642, -4.2518),
    ('Hull', 'England', 53.7676, -0.3274),
    ('Leeds', 'England', 53.8008, -1.5491),
    ('Leicester', 'England', 52.6369, -1.1398),
    ('Liverpool', 'England', 53.4084, -2.9916),
    ('London', 'England', 51.5072, -0.1276),
    ('Manchester', 'England', 53.4808, -2.2426),
    ('Newcastle', 'England', 54.9783, -1.6178),
    ('Norwich', 'England', 52.6309, 1.2974),
    ('Nottingham', 'England', 52.9548, -1.1581),
    ('Oxford', 'England', 51.7520, -1.2577),
    ('Plymouth', 'England', 50.3755, -4.1427),
    ('Portsmouth', 'England', 50.8198, -1.0880),
    ('Sheffield', 'England', 53.3811, -1.4701),
    ('Southampton', 'England', 50.9097, -1.4044),
    ('Stoke-on-Trent', 'England', 53.0027, -2.1794),
    ('Sunderland', 'England', 54.9069, -1.3838),
    ('Swansea', 'Wales', 51.6214, -3.9436),
    ('York', 'England', 53.9590, -1.0815),
    ('Inverness', 'Scotland', 57.4778, -4.2247),
], columns=['city', 'country', 'latitude', 'longitude'])


def plot_rainfall_exceedance(
    df,
    col_to_plot,
    cluster_col,
    clusters,
    cluster_colors,
    epochs=("1990-2020", "2050-2080"),
    mode="annual",
    exposure_years=None,
    figsize=None,
    xlim=None,
    title=None
):
    """
    Plot rainfall intensity exceedance curves by cluster.

    Parameters
    ----------
    df : DataFrame
        Event-level dataset.
    col_to_plot : str
        Rainfall intensity column.
    cluster_col : str
        Column identifying rainfall clusters.
    clusters : list
        Cluster identifiers.
    cluster_colors : list
        Colours corresponding to clusters.
    epochs : tuple
        Epochs to compare.
    mode : str
        'annual' = annual exceedance frequency (events/year).
        'conditional' = probability of exceedance conditional
                        on an event occurring.
    exposure_years : dict
        Total exposure in ensemble-years for each epoch.
        Required when mode='annual'.
    """

    if mode not in ["annual", "conditional"]:
        raise ValueError("mode must be 'annual' or 'conditional'")

    if mode == "annual" and exposure_years is None:
        raise ValueError("Provide exposure_years for annual frequency")

    if figsize is None:
        figsize = (14, 3)

    fig, axes = plt.subplots(1, len(clusters),figsize=figsize,sharey=True)

    axes = np.atleast_1d(axes)

    styles = {epochs[0]: ("-", 4, 0.35),epochs[1]: ("--", 1.8, 1)}
    
    for ax, (cluster, color) in zip(axes, zip(clusters, cluster_colors)):

        epoch_vals = {}

        for ep in epochs:
            vals = df.loc[
                (df[cluster_col] == cluster) &
                (df["epoch"] == ep),
                col_to_plot
            ].dropna().to_numpy()

            epoch_vals[ep] = vals

        # Calculate percentage change in event numbers
        n_baseline = len(epoch_vals[epochs[0]])
        n_future = len(epoch_vals[epochs[1]])

        if n_baseline > 0:
            pct_change = (n_future - n_baseline) / n_baseline * 100
        else:
            pct_change = np.nan

        for ep in epochs:

            vals = epoch_vals[ep]

            if len(vals) == 0:
                continue

            x = np.sort(np.unique(vals))

            count_exceed = np.array([
                np.count_nonzero(vals >= threshold)
                for threshold in x
            ])

            if mode == "conditional":
                y = count_exceed / len(vals)
            else:
                y = count_exceed / exposure_years[ep]

            ls, lw, alpha = styles[ep]

            # Add percentage change to future legend
            if ep == epochs[0]:
                label = f"{ep} (n={len(vals)})"
            else:
                label = f"{ep} (n={len(vals)}, \n +{(n_future - n_baseline)} or {pct_change:+.0f}%)"

            ax.plot(
                x, y,
                ls=ls,
                lw=lw,
                alpha=alpha,
                color=color,
                label=label
            )

        ax.set_yscale("log")
        ax.set_title(f"Cluster {cluster}")
        ax.legend(
            fontsize=6.5,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.22),
            ncol=1,
            frameon=False
        )

    # Axis labels
    fig.supxlabel("Peak rainfall intensity (mm/hr)")

    if mode == "conditional":
        ylabel = "Probability of exceedance\n(conditional on event > 30 mm/hr)"
    else:
        ylabel = "Annual exceedance frequency \n (events/year)"

    fig.supylabel(ylabel)

    if title is not None:
        fig.suptitle(title, y=1.05)

    for ax in axes[len(clusters):]:
        ax.set_visible(False)

    plt.tight_layout()
    plt.show()
