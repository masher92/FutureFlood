import os
import geopandas as gpd
import pandas as pd

# ── Versions: change these to switch the whole pipeline (e.g. to v5) ─────────────
EVENT_DETAILS_VERSION = 'EventDetails_v4'   # 'EventDetails_v5'
FLOOD_RESULTS_VERSION = '5km_total'         # '5km_total_v5'

# ── Our own data (Data/ folder next to Scripts/) ────────────────────────────────
MOLLY_DIR_FF    = "/scratch/hydro4/users/kv25483/FutureFlood/"
DATA_DIR        = MOLLY_DIR_FF + "Data/"
OUT_DIR         = DATA_DIR + EVENT_DETAILS_VERSION + "/"                 # event tables (steps 1-8)
FLOOD_ROOT      = DATA_DIR + "PluvialResults/" + FLOOD_RESULTS_VERSION + "/"  # flood results on 5km grid
V5_STEP1_DIR    = DATA_DIR + "EventDetails_v5_step1/"                  # step 1 run on the V5 flood results (catchments 23, 40, 105; Ens 01)

# Step 2 calculates soil saturation and Fu with two formulas. "v4": soil water / 1000 / porosity (the uncorrected formula of the V4 flood
# model inputs). "v5": also divided by the 0.225 m layer depth (the corrected formula of the V5 reruns). Old step 2 files name them _old / _new
# (and leave some V4 / V5 columns without a suffix); step 8 and load_events() rename them with this map.
SOIL_FORMULA_RENAMES = {"sat_at_peak_new": "sat_at_peak_v5", "sat_at_peak_old": "sat_at_peak_v4", "fu_at_peak_new": "fu_at_peak_v5", "fu_at_peak_old": "fu_at_peak_v4",
                        "fu_mean_m_new": "fu_mean_m_v5", "fu_min_m_new": "fu_min_m_v5", "fu_max_m_new": "fu_max_m_v5",
                        "fu_mean_m": "fu_mean_m_v4", "fu_min_m": "fu_min_m_v4", "fu_max_m": "fu_max_m_v4",
                        "sat_max": "sat_max_v5", "sat_min": "sat_min_v5", "pct_over1": "pct_over1_v5", "pct_under0": "pct_under0_v5"}
FINAL_TABLE     = OUT_DIR + "all_catchments_final.pkl"                   # the table analysis should read
CLUSTER_MAP     = OUT_DIR + "5km_cluster.pkl"                            # 5 km landscape clusters (step 6): one row per cell
# Which clustering the analysis uses: a column of CLUSTER_MAP (cluster_4 ... cluster_7; step 7 adds all of them to the events).
# FF_CLUSTER_COL=cluster_5 sets it for one run without changing this file.
CLUSTER_COL     = os.environ.get("FF_CLUSTER_COL", "cluster_5")
SOIL_STATIC_DIR = DATA_DIR + "SoilStaticVariables/"
SOIL_INFO_DIR   = DATA_DIR + "SoilInfo/"
CATCHMENT_SHP   = DATA_DIR + "CatchmentShapefiles/hyd_areas_GB_with_subcatchments.shp"
RAWLS_LOOKUP_FP = DATA_DIR + "Rawls_soil_lookup.csv"
ITL2_SHP        = DATA_DIR + "ITL2_JAN_2021_UK_BGC/ITL2_JAN_2021_UK_BGC_V2.shp"  # ITL2 regions

# Random forest outputs (3_AnalyseResults/4_RandomForest). FF_MODEL_DIR, set by check_notebooks.py, sends them to a test folder instead.
MODEL_DIR       = os.environ.get("FF_MODEL_DIR", DATA_DIR + "Models/")   # final models (notebook 5)
TUNED_PARAMS_FP = MODEL_DIR + "rf_tuned_params_{predictors}.json"        # tuned parameters of each predictor set (written by notebook 3; fill in with .format)
EVAL_DIR        = MODEL_DIR + "evaluation/"                              # metrics and importances of each evaluation run (notebooks 4, 4b)
EVAL_CACHE_DIR  = EVAL_DIR + "cache/"                                    # saved slow results, read again when RECOMPUTE = False
BC_CHECK_DIR    = DATA_DIR + "BiasCorrectionCheck/"                     # scan of the bias-corrected daily rainfall (BiasCorrectionFunctions.scan_member)
BC_RESULTS_DIR  = DATA_DIR + "ResultsWithAndWithoutBC/"                 # every analysis notebook run without and with the bias-correction errors (run_all_results.py)

# Paper figures: the figures/ folder of the clone of the Overleaf project (push them with Scripts/push_paper_figures.sh).
# FF_PAPER_FIG_DIR, set by check_notebooks.py, sends them to a test folder instead.
PAPER_DIR       = "/scratch/hydro4/users/kv25483/FutureFlood/Paper/overleaf/"
PAPER_FIG_DIR   = os.environ.get("FF_PAPER_FIG_DIR", PAPER_DIR + "figures/")
SLIDE_FIG_DIR   = os.environ.get("FF_SLIDE_FIG_DIR", DATA_DIR + "SlideFigures/")   # presentation figures (PNG), saved by save_slide_figure

# ── External inputs (other people's folders: read-only) ─────────────────────────
LA_FF            = "/scratch/hydro4/users/la17355/FUTURE-FLOOD/"
LA_FF5           = "/scratch/hydro5/users/la17355/FUTURE-FLOOD/"
RAINFALL_CSV_DIR = LA_FF + "UKCP_rainfall_events/fixed_threshold_30mm_with_volume/"
RAIN_CUBE_ROOT   = "/scratch/hydro5/users/ld14116/SDM_bias_correction/Hourly/"   # bias-corrected hourly rainfall
BC_DAILY_ROOT    = "/scratch/hydro5/users/ld14116/SDM_bias_correction/"   # bias-corrected daily rainfall ({ens}/1991_2080.nc, daily mean rate in mm/hr)
UKCP_PR_ROOT     = "/scratch/hydro4/shared_data/climate_projections/UKCP18/UKCP_local/Precipitation/"   # raw UKCP18 CPM rainfall (Hourly/5km/, Daily/5km/)
UKCP_5KM_GRID_FP = LA_FF + "UKCP_rainfall/5km/Ens_01/bc_pr_rcp85_land-cpm_uk_5km_01_1hr_19901201-19911130.nc"   # any UKCP file: gives the 5 km grid
SM_ROOT          = "/scratch/hydro4/shared_data/climate_projections/UKCP18/UKCP_local/Soil_moisture/5km_regridded/"
MODEL_BUILD_DIR  = LA_FF + "Data/Model_builds/Pluvial/v4/"
DEM_DIR          = MODEL_BUILD_DIR + "dem/"
SOIL_TEXTURE_DIR = MODEL_BUILD_DIR + "soil_texture/"
SINK_MASK_DIR    = MODEL_BUILD_DIR + "pluvial_sink_mask/"
POROSITY_CSV     = LA_FF + "Data/SoilTexture/USDA_soil_texture_effective_porosity.csv"
LANDCOVER_TIF    = LA_FF + "Data/CEH_landcover/resampled_30m/landcover_resampled_30m_nearest.tif"
WATERBODIES_DIR  = LA_FF5 + "Results/Pluvial/associate_layers/waterbodies/"
FLOOD_TIFS_DIR   = LA_FF5 + "Results/Pluvial/v4/tifs/"                   # 30m flood model outputs
REGIONS_SHP      = LA_FF5 + "Results/Pluvial/v4/#ss/plots/most_exposed_events_visualisation/by_region/ukcp18-uk-land-region-hires.shp"
CATCHMENT_LOOKUP_FP = LA_FF + "Data/CEH_catchments/CEH_IHU_with_coastline/hyd_areas_GB_with_subcatchments_no_spaces.csv"

ENSEMBLE_MEMBERS = ['01', '04', '05', '06', '07', '08', '09', '10', '11', '12', '13', '15']

# ── Catchments ──────────────────────────────────────────────────────────────────
CATCHMENTS = gpd.read_file(CATCHMENT_SHP)
catchment_lookup = pd.read_csv(CATCHMENT_LOOKUP_FP)
CATCHMENT_LOOKUP_DICT = dict(zip(catchment_lookup["HA_NUM"], catchment_lookup["HA_NAME"]))
