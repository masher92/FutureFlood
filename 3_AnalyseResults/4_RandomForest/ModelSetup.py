import os, sys, json
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, ShuffleSplit
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../2_ProcessEvents'))  # config.py, from any working directory
from config import TUNED_PARAMS_FP
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../shared'))
from load import DATA_TAG


# ---------------------------------------------------------------------------------------------------------------------
# Random forest settings (MODEL_SETTINGS): "tuned" reads the parameters notebook 3 saves, "fast" is for quick exploring
# ---------------------------------------------------------------------------------------------------------------------
FAST_RF_PARAMS = {"n_estimators": 100, "max_depth": 8}

def rf_params(setting="tuned", predictors="full"):
    """Random forest parameters: "tuned" (the tuning result of notebook 3 for this predictor set; FAST_RF_PARAMS if there is none yet), "fast", or a dict.

    Each predictor set (a name in PREDICTOR_SETS) has its own tuned parameters, because the best parameters depend on the predictors:
    the deep trees that suit "full" overfit with only the two "rainfall" predictors (cross-validated R² below 0)."""
    fp = TUNED_PARAMS_FP.format(predictors=predictors)
    if isinstance(setting, dict): params = setting
    elif setting == "fast": params = FAST_RF_PARAMS
    elif setting == "tuned" and os.path.exists(fp):
        with open(fp) as f: saved = json.load(f)
        params = saved["params"]; print(f"Tuned RF parameters ({saved['predictors']} predictors, {saved['subset']} events, saved {saved['date']}): {params}")
    elif setting == "tuned": params = FAST_RF_PARAMS; print(f"No tuned parameters in {fp}: run '3. TuneModel' with PREDICTORS = \"{predictors}\". Using FAST_RF_PARAMS.")
    else: raise ValueError("setting must be 'tuned', 'fast' or a dict of parameters")
    return {"random_state": 42, "n_jobs": -1, **params}

def make_rf(setting="tuned", predictors="full"): return RandomForestRegressor(**rf_params(setting, predictors))

def model_key(setting="tuned", predictors="full"):
    """Short name of a model setting for cache files: the setting name plus a hash of its parameters, so retuning starts a new cache."""
    import hashlib
    h = hashlib.md5(json.dumps(rf_params(setting, predictors), sort_keys=True, default=str).encode()).hexdigest()[:6]
    return f"{setting if isinstance(setting, str) else 'custom'}-{h}"


# ---------------------------------------------------------------------------------------------------------------------
# Cross-validation folds and hold-out splits (CV setting)
# ---------------------------------------------------------------------------------------------------------------------
def cv_groups(df, how="block", block=50_000):
    """Group of each event for grouped cross-validation: "block" (block x block m square of the peak cell: tests new places),
    "storm" (same ensemble member and day: keeps one storm in one fold) or "random" (no groups)."""
    if how == "block": return (df["rainpeak_x_coord"] // block).astype(int).astype(str) + "_" + (df["rainpeak_y_coord"] // block).astype(int).astype(str)
    if how == "storm": return df["ens_num"].astype(str) + "_" + df["hydro_year"].astype(str) + "_" + df["rainfall_peak_day_hydro_360day"].astype(str)
    if how == "random": return None
    raise ValueError("how must be 'block', 'storm' or 'random'")

def cv_folds(df, how="block", n_splits=5, seed=42):
    """(cv, groups) for cross_validate / cross_val_predict / RandomizedSearchCV: pass both, as cv=cv, groups=groups."""
    groups = cv_groups(df, how)
    return (KFold(n_splits, shuffle=True, random_state=seed) if groups is None else GroupKFold(n_splits)), groups

def holdout_split(df, how="block", test_size=0.25, seed=0):
    """Positional train and test indices; with groups, no group is in both."""
    groups = cv_groups(df, how)
    splitter = ShuffleSplit(1, test_size=test_size, random_state=seed) if groups is None else GroupShuffleSplit(1, test_size=test_size, random_state=seed)
    return next(splitter.split(df, groups=groups))


# ---------------------------------------------------------------------------------------------------------------------
# Saving slow results, so that later runs load them (RECOMPUTE setting)
# ---------------------------------------------------------------------------------------------------------------------
def cached(fp, compute, recompute=False):
    """Return the result saved at fp (+ DATA_TAG), or run compute(), save its result at fp and return it. recompute=True always runs compute()."""
    import pickle

    # Results made without the bias-correction artefacts (DROP_BC_ARTEFACTS in shared/load.py) get their own file
    fp = fp.replace(".pkl", f"{DATA_TAG}.pkl")
    if not recompute and os.path.exists(fp):
        print(f"Loaded saved result: {os.path.basename(fp)} (set RECOMPUTE = True to calculate it again)")
        with open(fp, "rb") as fh: return pickle.load(fh)
    out = compute(); os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "wb") as fh: pickle.dump(out, fh)
    return out
