import os, sys
import numpy as np
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../shared'))  # shared/load.py, from any working directory
from load import load_events, EPOCHS, DROP_BC_ARTEFACTS, DATA_TAG


# ---------------------------------------------------------------------------------------------------------------------
# The modelling data: events of one epoch with derived predictors and target, as every modelling notebook loads them
# ---------------------------------------------------------------------------------------------------------------------
def prep_for_modelling(fp, remove_events_with_zero_flooding, drop_bc_artefacts=DROP_BC_ARTEFACTS):
    """The event table (load_events) with the extras the models need: a random control variable, outflows with NaN as 0,
    the mean intensity of the rain cluster, and without the columns that are not predictors."""
    df = load_events(fp, remove_zero_flooding=remove_events_with_zero_flooding, flood_props=False, drop_bc_artefacts=drop_bc_artefacts)

    # A random predictor with a fixed seed: a variable that ranks below it carries no information
    df['random_variable'] = np.random.default_rng(42).normal(size=len(df))

    # No outflow is recorded as NaN, so it means the same as 0
    outflows = [f'peak_cell_outflow_{d}' for d in 'NSEW']
    df[outflows] = df[outflows].fillna(0)
    for level in ['t50', 't60', 't80']:
        df[f'cluster_mean_intensity_{level}'] = df[f'cluster_rain_total_{level}'] / df[f'cluster_n_cells_{level}'].replace(0, np.nan)

    # Remove identifiers, debugging columns and flood outcomes, which must not be predictors
    to_be_removed = {
        "floodpeak_found", "matched", "x_idx", "y_idx", "rainpeak_x_global", "rainpeak_y_global", "t_global", "rainpeak_t_local", "day_360",
        "max_precip_from_csv", "event_num", "time_mismatch", "ens", "t_local_rebased", "times", "values", "mismatch", "n_valid",
        "pct_over1_v5", "pct_under0_v5", "mean_sm_3_before_event", "mean_sm_4_before_event", "mean_sm_5_before_event",
        "neighbourhood_flood_10_area", "neighbourhood_flood_10_vol", "neighbourhood_flood_30_area", "neighbourhood_flood_30_vol",
        "threshold_flood_10_area_t50", "cluster_flood_10_area_t50", "threshold_flood_10_vol_t50", "cluster_flood_10_vol_t50",
        "threshold_flood_30_area_t50", "cluster_flood_30_area_t50", "threshold_flood_30_vol_t50", "cluster_flood_30_vol_t50",
        "threshold_flood_10_area_t60", "threshold_flood_10_vol_t60", "cluster_flood_10_vol_t60", "threshold_flood_30_area_t60",
        "cluster_flood_30_area_t60", "threshold_flood_30_vol_t60", "cluster_flood_30_vol_t60", "threshold_flood_10_area_t80",
        "threshold_flood_10_vol_t80", "cluster_flood_10_vol_t80", "threshold_flood_30_area_t80", "threshold_flood_30_vol_t80",
        "cluster_flood_30_vol_t80", "event_num.1", "date", "Unnamed: 0", "peak_cell_id", "rainfall_peak_day", "catchment_num",
        "peak_cell_edge_truncated_N", "peak_cell_edge_truncated_S", "peak_cell_edge_truncated_E", "peak_cell_edge_truncated_W",
        "peak_cell_near_catchment_boundary", "total_acc_n"}
    return df.drop(columns=to_be_removed, errors='ignore').copy()


def load_evaluation_data(fp, subset="all", epoch="1990-2020", drop_bc_artefacts=DROP_BC_ARTEFACTS):
    """Events of one epoch (EPOCHS in shared/load.py; models train on "1990-2020") with derived predictors and target, then the SUBSETS filter."""
    df = prep_for_modelling(fp, remove_events_with_zero_flooding=False, drop_bc_artefacts=drop_bc_artefacts)
    df = df[df['rainpeak_sm_day_before_onset'].notna()].copy()
    df['peak_cell_floodable_area_km2'] = df['peak_cell_floodable_area_m2'] * 0.000001
    df['prop_floodable_area_flooded'] = (df['rainpeak_10cm_area'] / df['peak_cell_floodable_area_km2']) * 100
    df['peak_share'] = df['peak_share'] * 100
    for side in ['before', 'after']:
        df[f'rainfall_{side}_peak_pct'] = df[f'rainfall_{side}_peak'] / df['rainpeak_total_precip'] * 100
    df = df[df["hydro_year"].between(*EPOCHS[epoch])]
    df = SUBSETS[subset](df[df['length_of_active_rain'] > 1]).reset_index(drop=True)
    print(f"{subset}, {epoch}: {len(df)} events")
    return df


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
    # the 'all variables' model of the presentation (slides 16-18)
    "core": ['rainpeak_peak_value', 'rainpeak_total_precip', 'hc_at_peak', 'fumax_at_peak', 'rainpeak_sm_day_before_onset', 'peak_position_ratio', 'd50',
             'peak_cell_slope_avg', 'peak_cell_elev_avg', 'peak_cell_elev_min', 'peak_cell_slope_max', 'max_2h', 'max_3h', 'max_6h', 'max_12h', 'max_16h',
             'random_variable']}

# Event subsets to toggle between (SUBSET setting); applied after keeping events with more than one wet timestep
SUBSETS = {"all": lambda d: d,
           "noScotland": lambda d: d[d['rainpeak_y_coord'] < 560000],    # drop events north of 560 km northing
           "unimodal": lambda d: d[d['modality'] == 'unimodal'],          # single-peaked storms only
           "flooded": lambda d: d[d['rainpeak_10cm_area'] > 0.05]}        # drop events with (near) zero flooding
