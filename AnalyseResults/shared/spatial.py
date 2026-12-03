import os, sys
import pandas as pd
import geopandas as gpd
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../ProcessEvents'))  # find config.py from any working directory
from config import REGIONS_SHP, CATCHMENTS

# Standard plotting order of the UKCP18 regions (north to south)
REGION_ORDER = ["North Scotland", "East Scotland", "West Scotland", "North West England", "North East England", "Yorkshire and Humber",
                "West Midlands", "East Midlands", "East of England", "Wales", "South West England", "South East England", "London"]

# ── UK cities (lat/lon), for city-level summaries ─────────────────────────────────
cities_df = pd.DataFrame([
    ('Aberdeen', 'Scotland', 57.1497, -2.0943), ('Belfast', 'Northern Ireland', 54.5973, -5.9301),
    ('Birmingham', 'England', 52.4862, -1.8904), ('Bradford', 'England', 53.7950, -1.7594),
    ('Brighton', 'England', 50.8225, -0.1372), ('Bristol', 'England', 51.4545, -2.5879),
    ('Cambridge', 'England', 52.2053, 0.1218), ('Cardiff', 'Wales', 51.4816, -3.1791),
    ('Coventry', 'England', 52.4068, -1.5197), ('Derby', 'England', 52.9225, -1.4746),
    ('Dundee', 'Scotland', 56.4620, -2.9707), ('Edinburgh', 'Scotland', 55.9533, -3.1883),
    ('Exeter', 'England', 50.7184, -3.5339), ('Glasgow', 'Scotland', 55.8642, -4.2518),
    ('Hull', 'England', 53.7676, -0.3274), ('Leeds', 'England', 53.8008, -1.5491),
    ('Leicester', 'England', 52.6369, -1.1398), ('Liverpool', 'England', 53.4084, -2.9916),
    ('London', 'England', 51.5072, -0.1276), ('Manchester', 'England', 53.4808, -2.2426),
    ('Newcastle', 'England', 54.9783, -1.6178), ('Norwich', 'England', 52.6309, 1.2974),
    ('Nottingham', 'England', 52.9548, -1.1581), ('Oxford', 'England', 51.7520, -1.2577),
    ('Plymouth', 'England', 50.3755, -4.1427), ('Portsmouth', 'England', 50.8198, -1.0880),
    ('Sheffield', 'England', 53.3811, -1.4701), ('Southampton', 'England', 50.9097, -1.4044),
    ('Stoke-on-Trent', 'England', 53.0027, -2.1794), ('Sunderland', 'England', 54.9069, -1.3838),
    ('Swansea', 'Wales', 51.6214, -3.9436), ('York', 'England', 53.9590, -1.0815),
    ('Inverness', 'Scotland', 57.4778, -4.2247)], columns=['city', 'country', 'latitude', 'longitude'])

def add_geometries(df, catchments=None):
    """Turn events into points at the peak rainfall cell and add their region (geo_region) and catchment (HA_NAME)."""
    regions_df = gpd.read_file(REGIONS_SHP); regions_df["region_geometry"] = regions_df.geometry
    catchments = (CATCHMENTS if catchments is None else catchments).copy(); catchments["catchment_geometry"] = catchments.geometry
    df = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["rainpeak_x_coord"], df["rainpeak_y_coord"]), crs=regions_df.crs)
    df = df.drop(columns=["index_right", "geo_region", "region_geometry", "HA_NAME", "catchment_geometry"], errors="ignore")  # in case joined before
    df = gpd.sjoin(df, regions_df[["geo_region", "region_geometry", "geometry"]], how="left", predicate="within").drop(columns=["index_right"], errors="ignore")
    df = gpd.sjoin(df, catchments[["HA_NAME", "catchment_geometry", "geometry"]], how="left", predicate="within").drop(columns=["index_right"], errors="ignore")
    return df
