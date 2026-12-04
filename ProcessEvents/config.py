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
FINAL_TABLE     = OUT_DIR + "all_catchments_final.pkl"                   # the table analysis should read
CLUSTER_MAP     = OUT_DIR + "5km_cluster.pkl"                            # 5 km landscape clusters (step 6): one row per cell
SOIL_STATIC_DIR = DATA_DIR + "SoilStaticVariables/"
SOIL_INFO_DIR   = DATA_DIR + "SoilInfo/"
CATCHMENT_SHP   = DATA_DIR + "CatchmentShapefiles/hyd_areas_GB_with_subcatchments.shp"
RAWLS_LOOKUP_FP = DATA_DIR + "Rawls_soil_lookup.csv"
ITL2_SHP        = DATA_DIR + "ITL2_JAN_2021_UK_BGC/ITL2_JAN_2021_UK_BGC_V2.shp"  # ITL2 regions

# ── External inputs (other people's folders: read-only) ─────────────────────────
LA_FF            = "/scratch/hydro4/users/la17355/FUTURE-FLOOD/"
LA_FF5           = "/scratch/hydro5/users/la17355/FUTURE-FLOOD/"
RAINFALL_CSV_DIR = LA_FF + "UKCP_rainfall_events/fixed_threshold_30mm_with_volume/"
RAIN_CUBE_ROOT   = "/scratch/hydro5/users/ld14116/SDM_bias_correction/Hourly/"   # bias-corrected hourly rainfall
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
