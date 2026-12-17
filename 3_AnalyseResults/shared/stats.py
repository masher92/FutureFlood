import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def fit_trend(years, values):
    """Linear trend: slope, baseline (mean of the first 20 years of data), % change over the period, p-value."""
    mask = ~np.isnan(values); years, values = years[mask], values[mask]
    if len(years) < 5: return pd.Series({"slope": np.nan, "pct_change": np.nan, "baseline": np.nan, "p_value": np.nan})
    slope, intercept, r_value, p_value, std_err = linregress(years, values)
    baseline = values[years <= years.min() + 20].mean()
    pct_change = (slope * (years.max() - years.min()) / baseline) * 100 if baseline != 0 else np.nan
    return pd.Series({"slope": slope, "baseline": baseline, "pct_change": pct_change, "p_value": p_value})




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
        for e in extra:
            row[f"r2_plus_{e}"] = r2_ols(np.column_stack([xv, d[e].to_numpy(float)]), yv)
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
    for k in range(1, len(idx)):
        R[k - 1, idx[0]], R[k - 1, idx[k]] = 1, -1
    out = pd.DataFrame({"slope": fit.params[names].values, "lo": ci[0].values, "hi": ci[1].values}, index=labels)
    if log_offset: out = 100 * (np.exp(out) - 1)
    return out, fit.wald_test(R, scalar=True)


# ----------------------------------------------------------------
# Effect of one class against another with the same mix of other drivers (used for intensity and timing, Q3 and Q4)
# ----------------------------------------------------------------

def stratified_effect(df, col, low, high, outcome, strata, min_n=5):
    """% more `outcome` in the events of class `high` than in those of class `low` (values of column `col`), with both classes weighted
    to the same mix of `strata` (columns of strata classes, e.g. total rainfall and duration). Only strata with at least `min_n` events
    of each class count; each stratum is weighted by its number of events of the two classes."""
    t = df[df[col].isin([low, high])].groupby([*strata, col], observed=True)[outcome].agg(["mean", "size"]).unstack(col)
    t = t[(t[("size", low)] >= min_n) & (t[("size", high)] >= min_n)]
    w = t[("size", low)] + t[("size", high)]
    return 100 * ((t[("mean", high)] * w).sum() / (t[("mean", low)] * w).sum() - 1)

def block_interval(df, stat, size=50_000, n=200, seed=0, x="rainpeak_x_coord", y="rainpeak_y_coord"):
    """95% interval of stat(df) from resampling whole `size` x `size` m squares of the peak cell (with replacement), because
    nearby events are not independent. stat: a function of a DataFrame that returns a number."""
    rng = np.random.default_rng(seed)
    idx = df.groupby([(df[x] // size).astype(int), (df[y] // size).astype(int)]).indices
    keys = list(idx)
    out = [stat(df.iloc[np.concatenate([idx[keys[k]] for k in rng.integers(0, len(keys), len(keys))])]) for _ in range(n)]
    return np.nanpercentile(out, [2.5, 97.5])


# ----------------------------------------------------------------
# Which landscape properties change the slope? (continuous version of group_slopes)
# ----------------------------------------------------------------

def slope_modifiers(df, var, outcome, modifiers, controls, step=1.0, block=50_000, log_offset=None):
    """How the slope of `outcome` on `var` changes with each property in `modifiers`, across all events.

    The model has the controls (and their squares), each modifier (standardised: mean 0, standard deviation 1), the slope
    variable `var` (per `step` units), and the interaction of `var` with each modifier. The interaction says how much the slope
    changes for a place one standard deviation higher in that property, with the other properties held constant. Each modifier
    is also fitted alone, because correlated properties (e.g. slope and elevation) share their effect in the joint model.
    Errors are clustered by `block` squares. log_offset: model log(outcome + log_offset); results in % (relative effect).
    Returns a DataFrame per modifier: the slope at mean properties, the change in slope per 1 SD (alone and together), 95% interval, p.
    """
    import statsmodels.formula.api as smf
    d = df.dropna(subset=[var, outcome] + list(controls) + list(modifiers)).copy()
    sq = lambda c: (d[c] // block).astype(int).astype(str)
    d["blk"] = sq("rainpeak_x_coord") + "_" + sq("rainpeak_y_coord")
    d["y"] = np.log(d[outcome] + log_offset) if log_offset else d[outcome]
    d["s"] = d[var] / step
    z = {m: f"z{i}" for i, m in enumerate(modifiers)}
    for m, c in z.items():
        d[c] = (d[m] - d[m].mean()) / d[m].std()
    ctrl = " + ".join(list(controls) + [f"I({c}**2)" for c in controls])
    pct = (lambda x: 100 * (np.exp(x) - 1)) if log_offset else (lambda x: x)

    def fit(cols):
        f = smf.ols(f"y ~ {ctrl} + " + " + ".join(cols) + " + s + " + " + ".join(f"s:{c}" for c in cols), d)
        return f.fit(cov_type="cluster", cov_kwds={"groups": d.blk})

    # Each property alone, then all together. The change in slope for +1 SD of the property: on the log scale, the % effect at
    # +1 SD minus the % effect at the mean (the interval uses the interval of the interaction term).
    def change(model, c):
        b, (lo, hi) = model.params["s"], model.conf_int().loc[f"s:{c}"]
        return [pct(b + x) - pct(b) for x in (model.params[f"s:{c}"], lo, hi)] + [model.pvalues[f"s:{c}"]]
    joint, rows = fit(list(z.values())), []
    for m, c in z.items():
        rows.append([m] + change(fit([c]), c) + change(joint, c))
    out = pd.DataFrame(rows, columns=["property", "alone", "alone_lo", "alone_hi", "alone_p", "together", "together_lo", "together_hi", "together_p"]).set_index("property")
    out.attrs["slope_at_mean"] = pct(joint.params["s"])
    return out
