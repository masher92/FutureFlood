import os, sys
import pandas as pd
import numpy as np
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../shared'))  # shared/load.py, from any working directory
from load import load_events

def prep_data(fp, remove_events_with_zero_flooding):
    """Event table with unphysical intensities removed (and optionally events with no flooding): see load_events."""
    return load_events(fp, remove_zero_flooding=remove_events_with_zero_flooding, flood_props=False)

def prep_for_modelling (fp, remove_events_with_zero_flooding):
    """prep_data plus modelling extras: random_variable, outflow NaN -> 0, cluster mean intensity, and meaningless columns dropped."""
    rainfall_events_all_df = load_events(fp, remove_zero_flooding=remove_events_with_zero_flooding, flood_props=False)
    rainfall_events_all_df['random_variable'] = np.random.normal(size=len(rainfall_events_all_df))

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
                     "t_local_rebased", "times", "values", "mismatch", 'n_valid', 'pct_over1', 'pct_under0',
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

def create_subset (df, sample_size, random_seed):
    
    ### Get smaller subset for fitting the model quicker (for testing)
    df= df.sample(n=sample_size, random_state=random_seed)  # adjust size to something that runs in seconds
    df.reset_index(inplace=True, drop=True)
    
    return df  

def create_temporal_subset (df, filter_before_or_after, filter_year):
    
    ### Get smaller subset for fitting the model quicker (for testing)
    if filter_before_or_after == 'before':
        df= df[df['start_year']<= filter_year]
    else:
        df= df[df['start_year']>= filter_year]
    df.reset_index(inplace=True, drop=True)
    
    return df     

# ---------------------------------------------------------------------------------------------------------------------
# Model evaluation settings shared by '3. ModelPerformanceEvaluation' and '3b. ModelPerformanceByCluster'
# ---------------------------------------------------------------------------------------------------------------------
# Predictor sets to toggle between (PREDICTORS setting) and compare: rainfall magnitude only vs everything
PREDICTOR_SETS = {
    "rainfall": ['rainpeak_peak_value', 'rainpeak_total_precip'],
    "full": ['rainpeak_peak_value', 'rainpeak_total_precip', 'hc_at_peak', 'fumax_at_peak', 'rainpeak_sm_day_before_onset',
             'peak_position_ratio', 'd50', 'gini', 'time_based_std', 'dry_ratio', 'max_quartile_index',
             'peak_cell_slope_avg', 'peak_cell_elev_avg', 'peak_cell_elev_min', 'peak_cell_slope_max', 'peak_cell_urban_prop',
             'cluster_n_cells_t50', 'cluster_n_cells_t80', 'max_2h', 'max_3h', 'max_6h', 'max_12h', 'max_16h',
             'cluster_flood_10_area_t60_new', 'cluster_flood_10_area_t80_new', 'random_variable']}

# Event subsets to toggle between (SUBSET setting); applied after keeping events with more than one wet timestep
SUBSETS = {"all": lambda d: d,
           "noScotland": lambda d: d[d['rainpeak_y_coord'] < 560000],    # drop events north of 560 km northing
           "unimodal": lambda d: d[d['modality'] == 'unimodal'],          # single-peaked storms only
           "flooded": lambda d: d[d['rainpeak_10cm_area'] > 0.05]}        # drop events with (near) zero flooding

def load_evaluation_data(fp, subset="all"):
    """Events up to 2020 for model evaluation: modelling table, derived predictors and target, then the SUBSETS filter."""
    df = prep_for_modelling(fp, remove_events_with_zero_flooding=False)
    df = df[df['rainpeak_sm_day_before_onset'].notna()].copy()
    df['peak_cell_floodable_area_km2'] = df['peak_cell_floodable_area_m2'] * 0.000001
    df['prop_floodable_area_flooded'] = (df['rainpeak_10cm_area'] / df['peak_cell_floodable_area_km2']) * 100
    df['peak_share'] = df['peak_share'] * 100
    for side in ['before', 'after']: df[f'rainfall_{side}_peak_pct'] = df[f'rainfall_{side}_peak'] / df['rainpeak_total_precip'] * 100
    for t in ['t60', 't80']: df[f'cluster_flood_10_area_{t}_new'] = df[f'cluster_flood_10_area_{t}'] - df['rainpeak_10cm_area']  # flooding in the rest of the storm cluster
    df = create_temporal_subset(df, "before", 2020)
    df = SUBSETS[subset](df[df['length_of_active_rain'] > 1]).reset_index(drop=True)
    print(f"{subset}: {len(df)} events")
    return df
