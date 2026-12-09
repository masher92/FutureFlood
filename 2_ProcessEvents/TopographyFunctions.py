# ================================================================
# Step 5: topography and land-cover statistics of each 5 km peak cell.
# The notebook 5.AddTopography+LandCoverStats calls catchment_cell_stats once per catchment.
# ================================================================
import os, warnings
import numpy as np
import pandas as pd
import rasterio
import rioxarray as rxr
import xarray as xr
from rasterio.features import geometry_mask
from rasterio.mask import mask
from rasterio.warp import Resampling, reproject
from HelperFunctions import find_matching_netcdf, filter_closer_to_catchment_xr_bounds
from config import CATCHMENTS, DEM_DIR, LANDCOVER_TIF, SINK_MASK_DIR, SM_ROOT, WATERBODIES_DIR

CELL_SIZE = 5000       # m, the UKCP grid
EDGE_WIDTH_PX = 3      # 30 m pixels along each edge of a cell used for the outflow scores
URBAN_CLASSES = [20, 21]   # CEH land cover: urban and suburban


# ----------------------------------------------------------------
# Shares of each 5 km cell, from 30 m rasters
# ----------------------------------------------------------------
def proportion_urban(fine_array, dem_info, coarse_da):
    """Share (0–1) of each 5 km cell that is urban or suburban. NaN pixels (outside the catchment) are left out."""
    coarse_array = np.full(np.squeeze(coarse_da.values).shape, np.nan, dtype=np.float32)
    urban = np.isin(fine_array, URBAN_CLASSES).astype(np.float32)
    urban[np.isnan(fine_array)] = np.nan
    reproject(source=urban, destination=coarse_array, src_transform=dem_info["transform"], src_crs=dem_info["crs"],
              dst_transform=coarse_da.rio.transform(), dst_crs=coarse_da.rio.crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.average)
    return coarse_array


def proportion_waterbody_inside_catchment(water_fine, inside_fine, src_transform, src_crs, coarse_da, nan_as_land=False):
    """
    Share (0–1) of the part of each 5 km cell inside the catchment that is water. NaN where no part of the cell is inside.

    water_fine:  30 m array, 1 = water, 0 = land, NaN = no data, on the same grid as inside_fine.
    inside_fine: 30 m boolean array, True = inside the catchment.
    nan_as_land: True: NaN pixels inside the catchment count as land; False: they are left out of the denominator.
    """
    coarse_shape = np.squeeze(coarse_da.values).shape
    inside = np.asarray(inside_fine, bool)
    if not nan_as_land: inside = inside & np.isfinite(water_fine)
    water = (inside & (np.nan_to_num(water_fine, nan=0.0) > 0)).astype(np.float32)
    kw = dict(src_transform=src_transform, src_crs=src_crs, dst_transform=coarse_da.rio.transform(), dst_crs=coarse_da.rio.crs,
              resampling=Resampling.sum, src_nodata=None, dst_nodata=0)

    # The number of water pixels and of inside pixels in each 5 km cell
    water_sum, inside_sum = np.zeros(coarse_shape, dtype=np.float32), np.zeros(coarse_shape, dtype=np.float32)
    reproject(water, water_sum, **kw)
    reproject(inside.astype(np.float32), inside_sum, **kw)
    out = np.full(coarse_shape, np.nan, dtype=np.float32)
    np.divide(water_sum, inside_sum, out=out, where=inside_sum > 0)
    return out


def proportion_inside_catchment_dem(inside_fine, src_transform, src_crs, coarse_da):
    """
    Share (0–1) of each 5 km cell inside the catchment, from a mask on the DEM grid. NaN where no part is inside.
    The denominator is the number of 30 m pixels a full 5 km cell holds, not the number in the DEM extent, so cells at
    the edge of the DEM are not overestimated.
    """
    inside_count = np.zeros(np.squeeze(coarse_da.values).shape, dtype=np.float32)
    reproject(np.asarray(inside_fine, np.float32), inside_count, src_transform=src_transform, src_crs=src_crs,
              dst_transform=coarse_da.rio.transform(), dst_crs=coarse_da.rio.crs, resampling=Resampling.sum, src_nodata=None, dst_nodata=0)
    out = inside_count / (abs(coarse_da.rio.transform().a) / abs(src_transform.a)) ** 2
    out[inside_count == 0] = np.nan
    return np.clip(out, 0, 1)


# ----------------------------------------------------------------
# Direction of flow out of a cell
# ----------------------------------------------------------------
def compute_flow_unit_vectors(dem_da, dz_dx, dz_dy):
    """Unit vectors (x, y) of the downhill direction of each pixel, with y pointing north whatever the row order."""
    y = dem_da.y.values
    y_increases_with_row = y[1] > y[0] if len(y) > 1 else True
    fx, fy = -dz_dx, (-dz_dy if y_increases_with_row else dz_dy)
    mag = np.sqrt(fx**2 + fy**2)
    mag = np.where(mag == 0, np.nan, mag)
    return fx / mag, fy / mag


def edge_outward_scores(fx_cell, fy_cell, edge_width=EDGE_WIDTH_PX):
    """
    How much the flow along each edge of a cell points out of it (mean outward component, −1 to 1), for N, S, E and W.
    Also returns, for each edge, True if the edge has no data (the cell is cut by the edge of the DEM).
    """
    ny, nx = fx_cell.shape
    if ny < 2 or nx < 2: return {e: np.nan for e in "NSEW"}, {e: True for e in "NSEW"}
    ew = max(1, min(edge_width, ny // 2, nx // 2))
    north_fy, south_fy, west_fx, east_fx = fy_cell[:ew, :], fy_cell[-ew:, :], fx_cell[:, :ew], fx_cell[:, -ew:]
    truncated = {'N': np.all(np.isnan(north_fy)), 'S': np.all(np.isnan(south_fy)), 'E': np.all(np.isnan(east_fx)), 'W': np.all(np.isnan(west_fx))}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice')
        scores = {'N': np.nanmean(north_fy), 'S': np.nanmean(-south_fy), 'E': np.nanmean(east_fx), 'W': np.nanmean(-west_fx)}
    return scores, truncated


def _stats(vals, funcs):
    """The functions applied to the non-NaN values, or NaN for each if all values are NaN."""
    return [np.nan] * len(funcs) if np.all(np.isnan(vals)) else [f(vals) for f in funcs]


# ----------------------------------------------------------------
# All the statistics of the peak cells of one catchment
# ----------------------------------------------------------------
def catchment_cell_stats(ha_num, events):
    """
    Topography and land-cover statistics of every peak cell (peak_cell_id) of one catchment's events.

    ha_num: catchment number (str). events: the catchment's rows of all_catchments.pkl.
    Returns one row per peak cell: slope and elevation of the cell and of the catchment, sink share, outflow scores per edge,
    and the urban, inside-catchment, water and floodable shares (%).
    """
    poly = CATCHMENTS[CATCHMENTS['HA_NUM'] == str(ha_num)].geometry.iloc[0]

    # The DEM, its slope (degrees) and the flow direction, and the sink mask
    dem_path = f"{DEM_DIR}dem_filled_30m_{ha_num}.tif"
    dem_da = rxr.open_rasterio(dem_path, masked=True).squeeze()
    sink_da = rxr.open_rasterio(f"{SINK_MASK_DIR}pluvial_sink_mask_30m_{ha_num}.tif", masked=True).squeeze()
    res_x, res_y = dem_da.rio.resolution()
    dz_dy, dz_dx = np.gradient(dem_da.values, abs(res_y), abs(res_x))
    slope_da = dem_da.copy(data=np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))))
    fx_vals, fy_vals = compute_flow_unit_vectors(dem_da, dz_dx, dz_dy)
    fx_da, fy_da = dem_da.copy(data=fx_vals), dem_da.copy(data=fy_vals)

    # Statistics of the whole catchment: the same for each of its cells
    slope_c, dem_c = slope_da.rio.clip([poly], drop=True), dem_da.rio.clip([poly], drop=True)
    catchment = {'catchment_slope_avg': float(slope_c.mean()), 'catchment_slope_max': float(slope_c.max()),
                 'catchment_elev_avg': float(dem_c.mean()), 'catchment_elev_max': float(dem_c.max()), 'catchment_elev_min': float(dem_c.min())}

    # The 30 m catchment mask on the DEM grid, and the 5 km grid around the catchment (from a soil moisture file)
    with rasterio.open(dem_path) as dem:
        dem_info = {"transform": dem.transform, "crs": dem.crs}
        dem_inside = geometry_mask([poly], out_shape=(dem.height, dem.width), transform=dem.transform, invert=True)
    with xr.open_dataset(find_matching_netcdf(os.path.join(SM_ROOT, 'Ens_01'), 1991, 1, 1)) as sm:
        grid_5km = filter_closer_to_catchment_xr_bounds(sm.isel(time=0), poly)["moisture_content_of_soil_layer"].rio.write_crs("EPSG:27700")

    # ----------------------------------------------------------------
    # Water, urban and inside-catchment shares on the 5 km grid
    # ----------------------------------------------------------------
    with rasterio.open(f'{WATERBODIES_DIR}waterbodies_{ha_num}.tif') as src:
        water = src.read(1)
        water[water == src.nodata] = np.nan
    assert water.shape == dem_inside.shape, "waterbodies raster is not on the DEM grid"
    water_5km = proportion_waterbody_inside_catchment(water, dem_inside, dem_info["transform"], dem_info["crs"], grid_5km)

    # Land cover 0 is outside the catchment
    with rasterio.open(LANDCOVER_TIF) as src:
        landcover, _ = mask(src, [poly], crop=True, nodata=0)
    landcover = landcover.astype(float)[0]
    landcover[landcover == 0] = np.nan
    urban_5km = proportion_urban(landcover, dem_info, grid_5km)
    inside_5km = proportion_inside_catchment_dem(dem_inside, dem_info["transform"], dem_info["crs"], grid_5km)

    # ----------------------------------------------------------------
    # Each peak cell
    # ----------------------------------------------------------------
    rows = []
    for peak_cell_id, one_cell in events.groupby('peak_cell_id'):

        # One peak_cell_id must always be one cell
        for col in ['rainpeak_x_coord', 'rainpeak_y_coord', 'rainpeak_x_idx', 'rainpeak_y_idx']:
            assert one_cell[col].nunique() == 1, (ha_num, peak_cell_id, col)
        x, y = one_cell['rainpeak_x_coord'].iloc[0], one_cell['rainpeak_y_coord'].iloc[0]

        # rainpeak_x_idx / _y_idx are local indices into the 5 km grid around the catchment (grid_5km)
        x_idx, y_idx = one_cell['rainpeak_x_idx'].iloc[0], one_cell['rainpeak_y_idx'].iloc[0]
        clip = lambda da: da.rio.clip_box(x - CELL_SIZE / 2, y - CELL_SIZE / 2, x + CELL_SIZE / 2, y + CELL_SIZE / 2).values
        slope_vals, sink_vals, dem_vals = clip(slope_da), clip(sink_da), clip(dem_da)
        mean_slope, max_slope = _stats(slope_vals, [np.nanmean, np.nanmax])
        mean_elev, max_elev, min_elev = _stats(dem_vals, [np.nanmean, np.nanmax, np.nanmin])
        scores, truncated = edge_outward_scores(clip(fx_da), clip(fy_da))
        rows.append({'peak_cell_id': peak_cell_id, 'peak_cell_slope_avg': mean_slope, 'peak_cell_slope_max': max_slope,
                     'peak_cell_elev_avg': mean_elev, 'peak_cell_elev_max': max_elev, 'peak_cell_elev_min': min_elev, **catchment,
                     'peak_cell_sink_frac': np.nan if np.all(np.isnan(sink_vals)) else np.nanmean(sink_vals > 0),
                     **{f'peak_cell_outflow_{e}': scores[e] for e in "NSEW"}, **{f'peak_cell_edge_truncated_{e}': truncated[e] for e in "NSEW"},
                     'peak_cell_near_catchment_boundary': any(truncated.values()),
                     'peak_cell_urban_prop': urban_5km[y_idx, x_idx] * 100, 'peak_cell_inside_prop': inside_5km[y_idx, x_idx] * 100,
                     'peak_cell_inside_water_prop': water_5km[y_idx, x_idx] * 100})
    topo = pd.DataFrame(rows)

    # The floodable share: the part of the cell inside the catchment that is not water
    topo['peak_cell_floodable_prop'] = topo['peak_cell_inside_prop'] * (100 - topo['peak_cell_inside_water_prop']) / 100
    topo['peak_cell_floodable_area_m2'] = topo['peak_cell_floodable_prop'] / 100 * CELL_SIZE**2
    return topo
