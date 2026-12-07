import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

def regional_period_summary(df, variables, region_col="geo_region", year_col="start_year",
                            start_period=(1990, 2020), nearfuture_period=(2020, 2050), future_period=(2050, 2080)):
    """Regional means, event counts and events/year for baseline, near-future and future periods, plus the absolute
    and % change from baseline to each future period. One row per region."""
    periods = {"baseline": (start_period, "1990_2020"), "nearfuture": (nearfuture_period, "2020_2050"), "future": (future_period, "2050_2080")}
    result = None
    for label, (period, suffix) in periods.items():
        subset = df[df[year_col].between(*period)]
        means = subset.groupby(region_col, observed=True)[variables].mean().add_suffix(f"_{suffix}")
        counts = subset.groupby(region_col, observed=True).size().rename(f"n_events_{suffix}")
        counts_mean = (subset.groupby(region_col, observed=True).size() / (period[1] - period[0] + 1)).rename(f"mean_events_per_year_{suffix}")
        combined = means.join(counts, how="outer").join(counts_mean, how="outer")
        result = combined if result is None else result.join(combined, how="outer")
    base = periods["baseline"][1]
    for future_label in ["nearfuture", "future"]:
        suffix = periods[future_label][1]
        for var in variables + ["n_events", "mean_events_per_year"]:
            result[f"{var}_change_{suffix}"] = result[f"{var}_{suffix}"] - result[f"{var}_{base}"]
            result[f"{var}_pct_change_{suffix}"] = result[f"{var}_change_{suffix}"] / result[f"{var}_{base}"] * 100
    return result.reset_index()

def fit_trend(years, values):
    """Linear trend: slope, baseline (mean of the first 20 years of data), % change over the period, p-value."""
    mask = ~np.isnan(values); years, values = years[mask], values[mask]
    if len(years) < 5: return pd.Series({"slope": np.nan, "pct_change": np.nan, "baseline": np.nan, "p_value": np.nan})
    slope, intercept, r_value, p_value, std_err = linregress(years, values)
    baseline = values[years <= years.min() + 20].mean()
    pct_change = (slope * (years.max() - years.min()) / baseline) * 100 if baseline != 0 else np.nan
    return pd.Series({"slope": slope, "baseline": baseline, "pct_change": pct_change, "p_value": p_value})

def regional_trends(df, region_col, value_col, agg_func, label):
    """Annual regional series (event count, or mean of value_col), then fit_trend per region."""
    annual = df.groupby([region_col, "start_year"], observed=True).size() if agg_func == "count" else df.groupby([region_col, "start_year"], observed=True)[value_col].mean()
    annual = annual.rename(label).reset_index()
    results = annual.groupby(region_col, observed=True).apply(lambda g: fit_trend(g["start_year"].values, g[label].values), include_groups=False).reset_index()
    results["variable"] = label
    return results

def partial_r2_for_catchment(df_catch, flood_metric='10cm_area'):
    """Incremental R² of soil moisture beyond rainfall. Uses the OLD table's column names (max_precip,
    mean_sm_2_before_event, 10cm_area): only for notebooks that read the old tables."""
    sm_cols, base_features = ['mean_sm_2_before_event'], ['max_precip']
    df = df_catch[base_features + sm_cols + [flood_metric]].dropna()
    if len(df) < 20: return np.nan  # too few events
    X_base_s = StandardScaler().fit_transform(df[base_features].values)
    X_full_s = StandardScaler().fit_transform(df[base_features + sm_cols].values)
    y = df[flood_metric].values
    r2_base = r2_score(y, LinearRegression().fit(X_base_s, y).predict(X_base_s))
    r2_full = r2_score(y, LinearRegression().fit(X_full_s, y).predict(X_full_s))
    return r2_base, r2_full, max(r2_full - r2_base, 0)  # clip at 0; negative = SM adds nothing


def regional_change_summary(df, val, severe, area_km2, base="1990-2020", fut="2050-2080", region_col="geo_region", per="member", yrs=30, epoch="epoch"):
    """Per region and epoch: event counts, events/yr, mean of val, val summed per year, events/yr with val > severe, the per-year
    values per 1000 km2, and the change in val/yr split into count and severity. per="member" or "total", as in spatial.area_stats."""
    periods = {tag: df[df[epoch] == tag] for tag in (base, fut)}
    summary = pd.concat([d.groupby(region_col)[val].agg(**{f"n_events_{tag}": "size", f"mean_{tag}": "mean"}) for tag, d in periods.items()], axis=1)
    cnt_cols = [f"n_events_{base}", f"n_events_{fut}"]; summary[cnt_cols] = summary[cnt_cols].fillna(0).astype(int)
    summary["n_events_change"] = summary[f"n_events_{fut}"] - summary[f"n_events_{base}"]
    summary["n_events_pct_change"] = summary["n_events_change"] / summary[f"n_events_{base}"] * 100
    summary["mean_change"] = summary[f"mean_{fut}"] - summary[f"mean_{base}"]
    for tag, d in periods.items():
        exposure = yrs * (d["ens_num"].nunique() if per == "member" else 1)  # years (x members)
        summary[f"events_per_yr_{tag}"] = summary[f"n_events_{tag}"] / exposure
        summary[f"total_per_yr_{tag}"] = (d.groupby(region_col)[val].sum() / exposure).reindex(summary.index).fillna(0)
        summary[f"severe_per_yr_{tag}"] = (d[d[val] > severe].groupby(region_col).size() / exposure).reindex(summary.index).fillna(0)
    for name in ["events_per_yr", "total_per_yr", "severe_per_yr"]:
        for tag in periods: summary[f"{name}_per1000km2_{tag}"] = summary[f"{name}_{tag}"] / area_km2 * 1000
    N0, N1, S0, S1 = summary[f"events_per_yr_{base}"], summary[f"events_per_yr_{fut}"], summary[f"mean_{base}"], summary[f"mean_{fut}"]
    summary["change_from_count"], summary["change_from_severity"] = (N1 - N0) * S0, N1 * (S1 - S0)  # these sum to the change in total_per_yr
    for c in ["change_from_count", "change_from_severity"]: summary[f"{c}_per1000km2"] = summary[c] / area_km2 * 1000
    return summary


# ----------------------------------------------------------------
# Flood response curves and their trends across the periods
# ----------------------------------------------------------------

def flood_curves(df, lines, outcome, panels=None, x="intensity_bin", min_n=30):
    """Mean, standard error and number of events of `outcome` per `x` bin, for each group of `lines` (and of `panels`).
    Groups with fewer than min_n events in a bin are left out. Returns a table indexed by ([panels,] lines, x)."""
    keys = [k for k in (panels, lines, x) if k]
    t = df.groupby(keys, observed=True)[outcome].agg(["mean", "sem", "size"]).rename(columns={"size": "n"})
    return t[t.n >= min_n]

def period_trends(df, by, outcome, x="intensity_bin", period="period", min_n=30):
    """Linear trend of `outcome` across the three periods (coded 0, 1, 2), fitted to the events of each `by` group and `x` bin.
    Returns slope (change per period step), its standard error, p-value and number of events."""
    step = {p: i for i, p in enumerate(df[period].cat.categories if hasattr(df[period], "cat") else sorted(df[period].dropna().unique()))}
    rows = []
    for (g, b), d in df.dropna(subset=[period, outcome]).groupby([by, x], observed=True):
        if len(d) < min_n or d[period].nunique() < 2: continue
        fit = linregress(d[period].map(step).astype(float), d[outcome])
        rows.append({by: g, x: b, "slope": fit.slope, "se": fit.stderr, "p_value": fit.pvalue, "n": len(d)})
    return pd.DataFrame(rows)

def cv_r2(df, cols, target, groups=None, n_splits=5, seed=0):
    """Cross-validated R² of a linear regression of target on cols. With groups (e.g. a cell id), no group is in two folds."""
    from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
    cv = KFold(n_splits, shuffle=True, random_state=seed) if groups is None else GroupKFold(n_splits)
    return r2_score(df[target], cross_val_predict(LinearRegression(), df[cols], df[target], cv=cv, groups=groups))


# ----------------------------------------------------------------
# Strength of the rainfall-flood relationship in each place
# ----------------------------------------------------------------

def r2_ols(X, y):
    """In-sample R² of a linear least-squares fit of y on the columns of X (with an intercept)."""
    A = np.column_stack([np.ones(len(y)), X])
    res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))

def coupling(df, keys, x, y, extra=(), min_n=20):
    """For each group of `keys`: number of events, share that flood (y > 0), Spearman rho of x and y, R² of y ~ x, and the R² when each
    `extra` column is added (columns r2_plus_<name>). Groups with fewer than min_n events are left out."""
    rows = []
    for k, d in df.dropna(subset=[x, y, *extra]).groupby(keys):
        if len(d) < min_n or d[x].nunique() < 3: continue
        xv, yv = d[x].to_numpy(float), d[y].to_numpy(float)
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        row.update(n=len(d), p_flood=(yv > 0).mean(), spearman=spearmanr(xv, yv)[0], r2=r2_ols(xv[:, None], yv))
        for e in extra: row[f"r2_plus_{e}"] = r2_ols(np.column_stack([xv, d[e].to_numpy(float)]), yv)
        rows.append(row)
    return pd.DataFrame(rows).set_index(keys)


# ----------------------------------------------------------------
# One slope per group, with a test that all groups have the same slope
# ----------------------------------------------------------------

def group_slopes(df, var, outcome, by, controls, step=1.0, groups=None, name=str, block=50_000, log_offset=None):
    """Slope of `outcome` on `var` (per `step` units of var) in each group of `by`, from one OLS model for all events.

    Each group has its own intercept, its own effect of the `controls` (and their squares) and its own slope. The errors are
    clustered by `block` x `block` m squares of the peak cell, because nearby events are not independent.
    log_offset: if given, the model is of log(outcome + log_offset) and the slopes are returned as % change per step (relative
    effect); otherwise they are in the units of outcome (absolute effect).
    groups: the groups to report, in order (default: all, sorted); name: their labels.
    Returns (DataFrame with slope, lo, hi (95% interval) per group, Wald test that all slopes are equal).
    """
    import statsmodels.formula.api as smf
    groups = sorted(df[by].dropna().unique()) if groups is None else list(groups)
    sq = lambda c: (d[c] // block).astype(int).astype(str)
    d = df.dropna(subset=[var, outcome] + list(controls))
    d = d[d[by].isin(groups)].assign(grp=lambda x: x[by].map(name), s=lambda x: x[var] / step)
    d = d.assign(blk=sq("rainpeak_x_coord") + "_" + sq("rainpeak_y_coord"), y=np.log(d[outcome] + log_offset) if log_offset else d[outcome])

    # Separate controls for each group, then one slope per group
    ctrl = "C(grp) * (" + " + ".join(list(controls) + [f"I({c}**2)" for c in controls]) + ")"
    fit = smf.ols(f"y ~ {ctrl} + C(grp):s", d).fit(cov_type="cluster", cov_kwds={"groups": d.blk})
    labels = [name(g) for g in groups]
    names = [f"C(grp)[{l}]:s" for l in labels]; ci = fit.conf_int().loc[names]

    # Wald test: slope of the first group minus each other group's slope, all zero
    R = np.zeros((len(names) - 1, len(fit.params))); idx = [fit.params.index.get_loc(n) for n in names]
    for k in range(1, len(idx)): R[k - 1, idx[0]], R[k - 1, idx[k]] = 1, -1
    out = pd.DataFrame({"slope": fit.params[names].values, "lo": ci[0].values, "hi": ci[1].values}, index=labels)
    if log_offset: out = 100 * (np.exp(out) - 1)
    return out, fit.wald_test(R, scalar=True)
