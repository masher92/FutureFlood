import os, sys
import numpy as np
import pandas as pd
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../2_ProcessEvents'))  # find config.py from any working directory
from config import FINAL_TABLE, SOIL_FORMULA_RENAMES, CLUSTER_COL
from spatial import add_geometries

# ── Shared definitions: change here, not in notebooks ─────────────────────────────
MAX_PLAUSIBLE_INTENSITY = 130    # mm/hr; events with a higher peak are treated as unphysical and dropped
# True: drop the events with a bad day in the bias-corrected rainfall (bc_artefact, step 7b; Diagnostics/BiasCorrectionArtefacts).
# The environment variable FF_DROP_BC_ARTEFACTS=0 keeps them for one run, e.g. run_all_results.py --with-bc-artefacts, to compare the results with the old version.
DROP_BC_ARTEFACTS = os.environ.get("FF_DROP_BC_ARTEFACTS", "1") == "1"
DATA_TAG = "_noBC" if DROP_BC_ARTEFACTS else ""   # added to the names of saved model results, so that results with and without these events stay apart
MIN_FLOODED_AREA = 0.1           # 10 cm flooded area below which an event counts as "no flooding"
# Epochs and periods are hydrological years (1 Dec - 30 Nov, named by the year they end), 30 years each; the data covers 1991-2080.
# The labels keep their old names: "1990-2020" is Dec 1990 - Nov 2020.
EPOCHS = {"1990-2020": (1991, 2020), "2050-2080": (2051, 2080)}
PERIODS = {"1990–2020": (1991, 2020), "2020–2050": (2021, 2050), "2050–2080": (2051, 2080)}
SEASON_MAP = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}

def bin_labels(edges): return [f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])] if edges[-1] != np.inf else bin_labels(edges[:-1]) + [f"{edges[-2]}+"]
INT_BINS = [30, 35, 40, 45, 50, 60, 70, np.inf]
LOADING_BINS = [0, 20, 40, 60, 80, 100]
PEAK_SHARE_BINS = [0, 0.20, 0.40, 0.60, 0.80, 1]
HC_BINS = [0, 0.5, 1, 1.5, 2, 3, 5, 8]
ACC_BINS = [30, 50, 70, 100, 140, 180, 220, np.inf]
LENGTH_BINS = [1, 10, 30, np.inf]   # timesteps of active rain: short, medium, long events
INT_LABELS, LOADING_LABELS, PEAK_SHARE_LABELS, HC_LABELS, ACC_LABELS = [bin_labels(b) for b in (INT_BINS, LOADING_BINS, PEAK_SHARE_BINS, HC_BINS, ACC_BINS)]
BINS = {"intensity_bin": ("rainpeak_peak_value", INT_BINS), "loading_bin": ("d50", LOADING_BINS), "peak_share_bin": ("peak_share", PEAK_SHARE_BINS),
        "hc_bin": ("hc_at_peak", HC_BINS), "accumulation_bin": ("total_acc", ACC_BINS), "length_bin": ("length_of_active_rain", LENGTH_BINS)}

# Names of the standard event groupings (columns made by load_events with bins / periods / epochs / seasons / regions),
# for settings such as LINES and PANELS in 2_FloodResponse/FloodResponseCurves.
GROUPS = {"period": "period", "epoch": "epoch", "region": "geo_region", "cluster": CLUSTER_COL, "moisture": "moisture_class", "season": "season",
          "length": "length_bin", "d50": "loading_bin", "peak_share": "peak_class", "hc": "hc_bin", "accumulation": "accumulation_bin",
          "modality": "modality"}
SEASON_ORDER = ["DJF", "MAM", "JJA", "SON"]

def group_order(df, col, orders=None):
    """Display order of a grouping column: its categories, an order in `orders` (e.g. {"geo_region": REGION_ORDER}), SEASON_ORDER, or sorted values."""
    if col is None: return None
    present = set(df[col].dropna().unique())
    if hasattr(df[col], "cat"): return [c for c in df[col].cat.categories if c in present]
    order = (orders or {}).get(col) or (SEASON_ORDER if col == "season" else sorted(present))
    return [c for c in order if c in present]

def add_bins(df):
    """Add the standard bins (intensity, loading, peak share, hydraulic conductivity, accumulation) and peak_class."""
    for name, (col, edges) in BINS.items():
        df[name] = pd.cut(df[col], bins=edges, labels=bin_labels(edges), include_lowest=True)
    df["peak_class"] = pd.cut(df["peak_share"], [0, 0.5, 0.8, 1.0], labels=["spread", "mixed", "peak-dominated"], include_lowest=True)
    df["moisture_class"] = pd.qcut(df["rainpeak_sm_day_before_onset"], 3, labels=["Dry", "Mid", "Wet"])   # terciles of antecedent soil moisture
    return df

def load_events(fp=FINAL_TABLE, remove_zero_flooding=False, flood_props=True, epochs=False, periods=False, bins=False, seasons=False, regions=False, drop_bc_artefacts=DROP_BC_ARTEFACTS):
    """Read the event table with the standard filters and derived columns.
    epochs=True keeps only the EPOCHS hydrological years and adds 'epoch'; periods=True adds 'period' (PERIODS, rows kept);
    bins/seasons/regions add the standard bins, 'season', and region/catchment from a spatial join.
    drop_bc_artefacts=True drops the events that step 7b marks (only if the table has the bc_artefact column)."""
    df = pd.read_pickle(fp)

    # Name the step 2 soil columns by their formula (_v4 / _v5); a table built by step 8 has these names already
    df = df.rename(columns=SOIL_FORMULA_RENAMES)
    df = df[df['rainpeak_peak_value'] < MAX_PLAUSIBLE_INTENSITY].copy()
    if drop_bc_artefacts and 'bc_artefact' in df: df = df[~df['bc_artefact']].copy()
    if remove_zero_flooding: df = df[df['rainpeak_10cm_area'] > MIN_FLOODED_AREA]
    if flood_props:
        df['peak_cell_floodable_area_km2'] = df['peak_cell_floodable_area_m2'] * 0.000001
        df['prop_floodable_area_flooded'] = (df['rainpeak_10cm_area'] / df['peak_cell_floodable_area_km2']) * 100
    if epochs:
        df = df[np.logical_or.reduce([df.hydro_year.between(*yrs) for yrs in EPOCHS.values()])].copy()
        df["epoch"] = np.select([df.hydro_year.between(*yrs) for yrs in EPOCHS.values()], list(EPOCHS), default=None)
    if periods: df["period"] = np.select([df.hydro_year.between(*yrs) for yrs in PERIODS.values()], list(PERIODS), default=None)
    if bins: df = add_bins(df)
    if seasons: df['season'] = df['start_month'].map(SEASON_MAP)
    if regions: df = add_geometries(df)
    return df
