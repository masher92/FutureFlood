import os, sys
import numpy as np
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../shared'))  # shared/load.py, from any working directory
from load import load_events, EPOCHS

def prep_data(fp, remove_events_with_zero_flooding):
    """Event table with unphysical intensities removed (and optionally events with no flooding): see load_events."""
    return load_events(fp, remove_zero_flooding=remove_events_with_zero_flooding, flood_props=False)

def prep_for_modelling (fp, remove_events_with_zero_flooding):
    """prep_data plus modelling extras: random_variable, outflow NaN -> 0, cluster mean intensity, and meaningless columns dropped."""
    rainfall_events_all_df = load_events(fp, remove_zero_flooding=remove_events_with_zero_flooding, flood_props=False)
    rainfall_events_all_df['random_variable'] = np.random.default_rng(42).normal(size=len(rainfall_events_all_df))  # fixed seed: same values every run

    # Set NAN values to 0 (as they should represent the same thing)
    rainfall_events_all_df[['peak_cell_outflow_N', 
                            'peak_cell_outflow_S', 'peak_cell_outflow_E','peak_cell_outflow_W']]=rainfall_events_all_df[[
        'peak_cell_outflow_N', 'peak_cell_outflow_S', 'peak_cell_outflow_E','peak_cell_outflow_W']].fillna(value=0)

    for level in ['t50', 't60', 't80']:
        rainfall_events_all_df[f'cluster_mean_intensity_{level}'] = (
            rainfall_events_all_df[f'cluster_rain_total_{level}'] / rainfall_events_all_df[f'cluster_n_cells_{level}'].replace(0, np.nan))    

    # Remove variables which carry no meaning
    variables = list(rainfall_events_all_df.columns)
    to_be_removed = {
                    #'x_coord', 'y_coord',
                    "floodpeak_found","matched",
                    'x_idx', 'y_idx', 'rainpeak_x_global', "rainpeak_y_global", 't_global','rainpeak_t_local', "day_360",
                   #  "start_month",
                     "max_precip_from_csv", "event_num", "time_mismatch", "ens",  
        # 'start_idx', 'stop_idx',
                     "t_local_rebased", "times", "values", "mismatch", 'n_valid', 'pct_over1_v5', 'pct_under0_v5',
                    # "10cm_volume", "30cm_area", "30cm_volume", "10cm_area", 
                    'mean_sm_3_before_event', 'mean_sm_4_before_event', 'mean_sm_5_before_event', 'neighbourhood_flood_10_area',
                     'neighbourhood_flood_10_vol', 'neighbourhood_flood_30_area', 'neighbourhood_flood_30_vol',
                    'threshold_flood_10_area_t50', 'cluster_flood_10_area_t50',  'threshold_flood_10_vol_t50',
                     'cluster_flood_10_vol_t50', 'threshold_flood_30_area_t50', 'cluster_flood_30_area_t50',
                     'threshold_flood_30_vol_t50','cluster_flood_30_vol_t50','threshold_flood_10_area_t60',
                    # 'cluster_flood_10_area_t60','cluster_flood_10_area_t80','cluster_flood_30_area_t80',
                    'threshold_flood_10_vol_t60','cluster_flood_10_vol_t60',
                     'threshold_flood_30_area_t60','cluster_flood_30_area_t60','threshold_flood_30_vol_t60',
                     'cluster_flood_30_vol_t60','threshold_flood_10_area_t80', 
                     'threshold_flood_10_vol_t80', 'cluster_flood_10_vol_t80', 'threshold_flood_30_area_t80',
                      'threshold_flood_30_vol_t80','cluster_flood_30_vol_t80', 
                     'event_num.1', 'date','Unnamed: 0', 'peak_cell_id',"rainfall_peak_day", "catchment_num",
                     'peak_cell_edge_truncated_N', 'peak_cell_edge_truncated_S', 'peak_cell_edge_truncated_E',
                     'peak_cell_edge_truncated_W',"peak_cell_near_catchment_boundary",
                     'total_acc_n'
                     #'se_min', 'se_max'
                    }

    rainfall_events_all_df = rainfall_events_all_df.drop(columns=to_be_removed, errors='ignore').copy()
    return rainfall_events_all_df


def create_temporal_subset(df, filter_before_or_after, filter_year):
    """Events of hydrological years up to and including filter_year ("before") or from filter_year ("after"), as the epochs in shared/load.py."""
    df = df[df['hydro_year'] <= filter_year] if filter_before_or_after == 'before' else df[df['hydro_year'] >= filter_year]
    return df.reset_index(drop=True)

# ---------------------------------------------------------------------------------------------------------------------
# Predictor sets and event subsets shared by all modelling notebooks (PREDICTORS and SUBSET settings)
# ---------------------------------------------------------------------------------------------------------------------
# Predictor sets to toggle between (PREDICTORS setting) and compare: rainfall magnitude only vs everything
PREDICTOR_SETS = {
    "rainfall": ['rainpeak_peak_value', 'rainpeak_total_precip'],
    # Does the soil add to the rainfall? Its state at the event, or its fixed properties (compare them in notebook 4, section 3b).
    # The state uses the _v4 formula, because the floods come from the V4 model, whose initial soil used that formula.
    "rainfall_soil_state": ['rainpeak_peak_value', 'rainpeak_total_precip', 'fu_at_peak_v4', 'sat_at_peak_v4', 'rainpeak_sm_day_before_onset'],
    "rainfall_soil_capacity": ['rainpeak_peak_value', 'rainpeak_total_precip', 'fumax_at_peak', 'hc_at_peak'],
    "full": ['rainpeak_peak_value', 'rainpeak_total_precip', 'hc_at_peak', 'fumax_at_peak', 'rainpeak_sm_day_before_onset',
             'peak_position_ratio', 'd50', 'gini', 'time_based_std', 'dry_ratio', 'max_quartile_index',
             'peak_cell_slope_avg', 'peak_cell_elev_avg', 'peak_cell_elev_min', 'peak_cell_slope_max', 'peak_cell_urban_prop',
             'cluster_n_cells_t50', 'cluster_n_cells_t80', 'max_2h', 'max_3h', 'max_6h', 'max_12h', 'max_16h',
             'random_variable'],
    # notebook 1's list (1. CompareModelsAndPredictorSets): the 'all variables' model of the presentation (slides 16-18)
    "core": ['rainpeak_peak_value', 'rainpeak_total_precip', 'hc_at_peak', 'fumax_at_peak', 'rainpeak_sm_day_before_onset', 'peak_position_ratio', 'd50',
             'peak_cell_slope_avg', 'peak_cell_elev_avg', 'peak_cell_elev_min', 'peak_cell_slope_max', 'max_2h', 'max_3h', 'max_6h', 'max_12h', 'max_16h',
             'random_variable']}

# Event subsets to toggle between (SUBSET setting); applied after keeping events with more than one wet timestep
SUBSETS = {"all": lambda d: d,
           "noScotland": lambda d: d[d['rainpeak_y_coord'] < 560000],    # drop events north of 560 km northing
           "unimodal": lambda d: d[d['modality'] == 'unimodal'],          # single-peaked storms only
           "flooded": lambda d: d[d['rainpeak_10cm_area'] > 0.05]}        # drop events with (near) zero flooding

def load_evaluation_data(fp, subset="all", epoch="1990-2020"):
    """Events of one epoch (EPOCHS in shared/load.py; models train on "1990-2020") with derived predictors and target, then the SUBSETS filter."""
    df = prep_for_modelling(fp, remove_events_with_zero_flooding=False)
    df = df[df['rainpeak_sm_day_before_onset'].notna()].copy()
    df['peak_cell_floodable_area_km2'] = df['peak_cell_floodable_area_m2'] * 0.000001
    df['prop_floodable_area_flooded'] = (df['rainpeak_10cm_area'] / df['peak_cell_floodable_area_km2']) * 100
    df['peak_share'] = df['peak_share'] * 100
    for side in ['before', 'after']: df[f'rainfall_{side}_peak_pct'] = df[f'rainfall_{side}_peak'] / df['rainpeak_total_precip'] * 100
    df = df[df["hydro_year"].between(*EPOCHS[epoch])]
    df = SUBSETS[subset](df[df['length_of_active_rain'] > 1]).reset_index(drop=True)
    print(f"{subset}, {epoch}: {len(df)} events")
    return df

# ---------------------------------------------------------------------------------------------------------------------
# Random forest settings and cross-validation folds, shared by all modelling notebooks
# ---------------------------------------------------------------------------------------------------------------------
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold, GroupShuffleSplit, ShuffleSplit
from config import DATA_DIR
# FF_MODEL_DIR (set by check_notebooks.py) sends saved models and evaluation results to a test folder instead
MODEL_DIR = os.environ.get("FF_MODEL_DIR", DATA_DIR + "Models/")
TUNED_PARAMS_FP = MODEL_DIR + "rf_tuned_params.json"   # written by '3. TuneModel'
FAST_RF_PARAMS = {"n_estimators": 100, "max_depth": 8}  # quick settings for exploring; MODEL_SETTINGS = "fast"

def rf_params(setting="tuned", fp=TUNED_PARAMS_FP):
    """Random forest parameters: "tuned" (the saved tuning result; FAST_RF_PARAMS if there is none yet), "fast", or a dict."""
    if isinstance(setting, dict): params = setting
    elif setting == "fast": params = FAST_RF_PARAMS
    elif setting == "tuned" and os.path.exists(fp):
        with open(fp) as f: saved = json.load(f)
        params = saved["params"]; print(f"Tuned RF parameters ({saved['predictors']} predictors, {saved['subset']} events, saved {saved['date']}): {params}")
    elif setting == "tuned": params = FAST_RF_PARAMS; print(f"No tuned parameters in {fp}: run '3. TuneModel'. Using FAST_RF_PARAMS.")
    else: raise ValueError("setting must be 'tuned', 'fast' or a dict of parameters")
    return {"random_state": 42, "n_jobs": -1, **params}

def make_rf(setting="tuned"): return RandomForestRegressor(**rf_params(setting))

def model_key(setting="tuned"):
    """Short name of a model setting for cache files: the setting name plus a hash of its parameters, so retuning starts a new cache."""
    import hashlib
    h = hashlib.md5(json.dumps(rf_params(setting), sort_keys=True, default=str).encode()).hexdigest()[:6]
    return f"{setting if isinstance(setting, str) else 'custom'}-{h}"

def cached(fp, compute, recompute=False):
    """Return the result saved at fp, or run compute(), save its result at fp and return it. recompute=True always runs compute()."""
    import pickle
    if not recompute and os.path.exists(fp):
        print(f"Loaded saved result: {os.path.basename(fp)} (set RECOMPUTE = True to calculate it again)")
        with open(fp, "rb") as fh: return pickle.load(fh)
    out = compute(); os.makedirs(os.path.dirname(fp), exist_ok=True)
    with open(fp, "wb") as fh: pickle.dump(out, fh)
    return out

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
