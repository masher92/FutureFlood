import rioxarray as rxr
import numpy as np
import pandas as pd
import os
import xarray as xr
from rasterio.enums import Resampling
import rasterio
from shapely.geometry import box
import geopandas as gpd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples

from config import RAINFALL_CSV_DIR, CATCHMENT_LOOKUP_DICT, OUT_DIR, CATCHMENTS, ENSEMBLE_MEMBERS
from HelperFunctions import (extract_ha_num, load_soil_grids, aggregate_to_coarse_grid, 
                            find_matching_netcdf, filter_closer_to_catchment_xr_bounds)

NETCDF_DIR = "/scratch/hydro4/shared_data/climate_projections/UKCP18/UKCP_local/Soil_moisture/5km_regridded/"
POROSITY_CSV = "/scratch/hydro4/users/la17355/FUTURE-FLOOD/Data/SoilTexture/USDA_soil_texture_effective_porosity.csv"
SOIL_TEXTURE_DIR = "/scratch/hydro4/users/la17355/FUTURE-FLOOD/Data/Model_builds/Pluvial/v4/soil_texture/"
SOILS_LOOKUP_CSV = "../../Data/Rawls_soil_lookup.csv"

def summarise_cluster_similarity(gb_gdf, cluster_col, feature_cols):

    # use exactly the matrix the clustering saw (log hc first if you did that for clustering)
    Z = pd.DataFrame(StandardScaler().fit_transform(gb_gdf[feature_cols]),
                     columns=feature_cols, index=gb_gdf.index)
    Z['cluster'] = gb_gdf[cluster_col].values

    # --- 1. per-feature spread within each region (1.0 = as variable as all of GB) ---
    within_sd = Z.groupby('cluster')[feature_cols].std()

    # --- 2. overall tightness: RMS distance of cells to their region centroid ---
    centroids = Z.groupby('cluster')[feature_cols].transform('mean')
    Z['d2'] = ((Z[feature_cols] - centroids) ** 2).sum(axis=1)

    # --- 3. separation from other regions (silhouette, averaged per region) ---
    Z['sil'] = silhouette_samples(Z[feature_cols].values, Z['cluster'].values)

    summary = pd.DataFrame({
        'n_cells':   Z.groupby('cluster').size(),
        'area_km2':  Z.groupby('cluster').size() * 25,
        'rms_dist':  np.sqrt(Z.groupby('cluster')['d2'].mean()),
        'mean_sd':   within_sd.mean(axis=1),
        'worst_sd':  within_sd.max(axis=1),
        'silhouette': Z.groupby('cluster')['sil'].mean(),
    }).join(within_sd.add_prefix('sd_'))

    # --- 4. spatial compactness (1 = perfectly convex blob) ---
    dissolved = gb_gdf.dissolve(by=cluster_col)
    summary['compactness'] = dissolved.area / dissolved.convex_hull.area

    summary = summary.sort_values('rms_dist')
    # print(summary.round(2))
    return summary


def build_catchment_grid(TARGET_HA):
    boundary_gdf = CATCHMENTS[CATCHMENTS['HA_NUM'] == str(TARGET_HA)]
    CATCHMENT_POLY = boundary_gdf.geometry.iloc[0]

    # ---------- DEM and slope (30 m) ----------
    dem_path = f"/scratch/hydro4/users/la17355/FUTURE-FLOOD/Data/Model_builds/Pluvial/v4/dem/dem_filled_30m_{TARGET_HA}.tif"
    dem_da = rxr.open_rasterio(dem_path, masked=True).squeeze()
    res_x, res_y = dem_da.rio.resolution()
    dz_dy, dz_dx = np.gradient(dem_da.values, abs(res_y), abs(res_x))
    slope_da = dem_da.copy(data=np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))))

    # ---------- 5 km template ----------
    soil_moisture_5km_fp = find_matching_netcdf(os.path.join(NETCDF_DIR, 'Ens_01'), 1991, 1, 1)
    with xr.open_dataset(soil_moisture_5km_fp) as sm:
        template = filter_closer_to_catchment_xr_bounds(
            sm.isel(time=0), CATCHMENT_POLY)["moisture_content_of_soil_layer"].load()
    template = template.rio.write_crs("EPSG:27700")
    target_shape = np.squeeze(template.values).shape

    def to_5km(da, how):
        return da.rio.reproject_match(template, resampling=how).values

    # ---------- topography on 5 km grid ----------
    valid = dem_da.notnull().astype('float32')
    grid_vars = {'slope_avg': to_5km(slope_da, Resampling.average),'slope_max': to_5km(slope_da, Resampling.max),
        'elev_avg':  to_5km(dem_da,   Resampling.average),'elev_max':  to_5km(dem_da,   Resampling.max),
        'elev_min':  to_5km(dem_da,   Resampling.min), 'coverage':  to_5km(valid,    Resampling.average)}

    # ---------- soils on 5 km grid ----------
    with rasterio.open(dem_path) as dem:
        dem_info = {"bounds": box(*dem.bounds), "transform": dem.transform, "crs": dem.crs,
                    "width": dem.width, "height": dem.height, "mask": dem.read(1)}

    ha_num = extract_ha_num(dem_path)
    soil_grids = load_soil_grids(POROSITY_CSV, SOILS_LOOKUP_CSV, SOIL_TEXTURE_DIR, [TARGET_HA])
    if ha_num not in soil_grids:
        raise KeyError(f"No soil-texture raster found for HA {ha_num}")

    lu_data       = soil_grids[ha_num]["lu"]
    hc_data       = soil_grids[ha_num]["hc"]
    porosity_data = soil_grids[ha_num]["porosity"]
    fumax_data    = porosity_data * lu_data

    grid_vars['hc']    = np.asarray(aggregate_to_coarse_grid(hc_data,    dem_info, template)).reshape(target_shape)
    grid_vars['fumax'] = np.asarray(aggregate_to_coarse_grid(fumax_data, dem_info, template)).reshape(target_shape)

    # ---------- flatten to a table ----------
    ny, nx = grid_vars['slope_avg'].shape
    xs = template.projection_x_coordinate.values
    ys = template.projection_y_coordinate.values
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')

    grid_df = pd.DataFrame({'catchment_num': TARGET_HA, 'y_idx': yy.ravel(), 'x_idx': xx.ravel(),
        'x_coord': np.tile(xs, ny), 'y_coord': np.repeat(ys, nx),
        **{k: v.ravel() for k, v in grid_vars.items()},}).dropna(subset=['slope_avg'])
    return grid_df

cities_df = pd.DataFrame([
    ('Aberdeen', 'Scotland', 57.1497, -2.0943),
    ('Belfast', 'Northern Ireland', 54.5973, -5.9301),
    ('Birmingham', 'England', 52.4862, -1.8904),
    ('Bradford', 'England', 53.7950, -1.7594),
    ('Brighton', 'England', 50.8225, -0.1372),
    ('Bristol', 'England', 51.4545, -2.5879),
    ('Cambridge', 'England', 52.2053, 0.1218),
    ('Cardiff', 'Wales', 51.4816, -3.1791),
    ('Coventry', 'England', 52.4068, -1.5197),
    ('Derby', 'England', 52.9225, -1.4746),
    ('Dundee', 'Scotland', 56.4620, -2.9707),
    ('Edinburgh', 'Scotland', 55.9533, -3.1883),
    ('Exeter', 'England', 50.7184, -3.5339),
    ('Glasgow', 'Scotland', 55.8642, -4.2518),
    ('Hull', 'England', 53.7676, -0.3274),
    ('Leeds', 'England', 53.8008, -1.5491),
    ('Leicester', 'England', 52.6369, -1.1398),
    ('Liverpool', 'England', 53.4084, -2.9916),
    ('London', 'England', 51.5072, -0.1276),
    ('Manchester', 'England', 53.4808, -2.2426),
    ('Newcastle', 'England', 54.9783, -1.6178),
    ('Norwich', 'England', 52.6309, 1.2974),
    ('Nottingham', 'England', 52.9548, -1.1581),
    ('Oxford', 'England', 51.7520, -1.2577),
    ('Plymouth', 'England', 50.3755, -4.1427),
    ('Portsmouth', 'England', 50.8198, -1.0880),
    ('Sheffield', 'England', 53.3811, -1.4701),
    ('Southampton', 'England', 50.9097, -1.4044),
    ('Stoke-on-Trent', 'England', 53.0027, -2.1794),
    ('Sunderland', 'England', 54.9069, -1.3838),
    ('Swansea', 'Wales', 51.6214, -3.9436),
    ('York', 'England', 53.9590, -1.0815),
    ('Inverness', 'Scotland', 57.4778, -4.2247),
], columns=['city', 'country', 'latitude', 'longitude'])