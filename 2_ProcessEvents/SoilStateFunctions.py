# ================================================================
# Step 2: soil state at each event (saturation, Fu) and the static soil values at the peak cell
# The notebook 2.CreateDynamicSoilTings and the script createdynamic.py both call these functions, so the logic exists only here.
# ================================================================
import glob, math, os
import numpy as np
import pandas as pd
import rasterio
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
from shapely.geometry import box
from HelperFunctions import extract_ha_num, load_soil_grids, filter_closer_to_catchment_xr_bounds, aggregate_to_coarse_grid, find_matching_netcdf, resample_to_30m_array
import config

LAYER_DEPTH_M = 0.225   # soil layer depth used by the _v5 formula (see 3_AnalyseResults/Diagnostics/CheckSaturationAboveOne)


class PeakCellMismatch(Exception):
    """The peak cell of step 1 does not fall on the same coordinates in the soil moisture grid."""


def _sm_grid(fp, time_index, poly):
    """One day of the UKCP soil moisture (kg/m²) at 5 km, cut to the catchment, with its CRS set."""
    with xr.open_dataset(fp) as ds:
        grid = filter_closer_to_catchment_xr_bounds(ds.isel(time=time_index), poly)["moisture_content_of_soil_layer"]
        return grid.rio.write_crs("EPSG:27700").load()


def _to_5km(arr_30m, dem_info, grid):
    """Mean of a 30 m array over each 5 km cell of grid, as a 2-D numpy array."""
    return aggregate_to_coarse_grid(arr_30m, dem_info, grid).reshape(np.squeeze(grid.values).shape)


def load_static_soil(ha_num, poly):
    """Read the DEM and the static soil grids (porosity, Lu, Ks, FUmax) of one catchment at 30 m, and their 5 km means.

    Returns a dict with the 30 m arrays, the DEM information and mask, and the 5 km means of Lu, Ks and FUmax.
    """
    ha_num = str(ha_num)

    # DEM of the catchment: its grid is the 30 m grid of all the soil arrays; -9999 marks cells outside the catchment
    dem_files = [p for p in glob.glob(os.path.join(config.DEM_DIR, "*.tif")) if extract_ha_num(p) == ha_num]
    if not dem_files: raise FileNotFoundError(f"No DEM found for HA_NUM {ha_num} in {config.DEM_DIR}")
    with rasterio.open(dem_files[0]) as dem:
        dem_info = {"bounds": box(*dem.bounds), "transform": dem.transform, "crs": dem.crs, "width": dem.width, "height": dem.height, "mask": dem.read(1)}

    # Porosity, effective depth (Lu) and Ks from the soil texture, and FUmax = porosity × Lu
    grids = load_soil_grids(config.POROSITY_CSV, config.RAWLS_LOOKUP_FP, config.SOIL_TEXTURE_DIR, [ha_num])
    if ha_num not in grids: raise KeyError(f"No soil-texture raster found for HA {ha_num}")
    s = {"dem_info": dem_info, "dem_mask": dem_info["mask"] == -9999, "porosity": grids[ha_num]["porosity"], "lu": grids[ha_num]["lu"], "hc": grids[ha_num]["hc"]}
    s["fumax"] = s["porosity"] * s["lu"]

    # 5 km means on the soil moisture grid (any day of any file gives the grid)
    grid = _sm_grid(config.SM_ROOT + 'Ens_10/r001i1p02242_20651201-20661130_mrso.nc', 0, poly)
    for k in ("lu", "hc", "fumax"):
        s[f"{k}_5km"] = _to_5km(s[k], dem_info, grid)
    return s


def soil_state_at_event(row, ens_str, static, poly):
    """Soil saturation and Fu at the start of one event, with both formulas, and the static soil values at the peak cell.

    The day's soil moisture (kg/m²) is resampled to 30 m and converted to saturation: _v4 = water / 1000 / porosity (the
    formula of the V4 flood model inputs); _v5 = also divided by LAYER_DEPTH_M. Both are clipped to 0–1, converted to the
    remaining storage Fu = Lu × porosity × (1 − saturation), and averaged back to 5 km. Returns a dict, or None when no soil
    moisture file matches the date. Raises PeakCellMismatch when the step 1 peak cell does not match the soil grid.
    """
    year, month, day, event_num = int(row["start_year"]), int(row["start_month"]), int(row["start_day"]), int(row["event_num"])
    fp = find_matching_netcdf(os.path.join(config.SM_ROOT, f"Ens_{ens_str}"), year, month, day)
    if fp is None:
        print(f"Skipping event {event_num}: no matching NetCDF"); return None

    # Soil moisture on the day the event starts. The peak cell of step 1 must fall on the same coordinates in this grid.
    grid = _sm_grid(fp, (int(row["start_indices"]) - 1) // 24, poly)
    yi, xi = row["rainpeak_y_idx"], row["rainpeak_x_idx"]
    px, py = grid.projection_x_coordinate.values[xi], grid.projection_y_coordinate.values[yi]
    if row['rainpeak_x_coord'] != px and row['rainpeak_y_coord'] != py:
        raise PeakCellMismatch(f"event {event_num}: soil grid peak {px, py}, step 1 peak {row['rainpeak_x_coord'], row['rainpeak_y_coord']}")
    sm_30m = resample_to_30m_array(grid, static["dem_info"])

    # ----------------------------------------------------------------
    # Saturation with both formulas, before clipping; the _v5 statistics record how often it is above 1
    # ----------------------------------------------------------------
    por, lu, dem_mask = static["porosity"], static["lu"], static["dem_mask"]
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = {"v5": ((sm_30m / 1000.0) / LAYER_DEPTH_M) / por, "v4": (sm_30m / 1000.0) / por}
    valid = ~dem_mask & np.isfinite(raw["v5"]); n_valid = int(valid.sum())
    out = {"event_num": event_num, "ens_num": ens_str, "date": f"{year}-{month:02d}-{day:02d}", "n_valid": n_valid,
           "pct_over1_v5": 100 * int((raw["v5"][valid] > 1).sum()) / n_valid if n_valid else np.nan,
           "pct_under0_v5": 100 * int((raw["v5"][valid] < 0).sum()) / n_valid if n_valid else np.nan,
           "sat_max_v5": float(np.nanmax(raw["v5"][valid])) if n_valid else np.nan,
           "sat_min_v5": float(np.nanmin(raw["v5"][valid])) if n_valid else np.nan}

    # Clip to 0–1, convert to Fu (m), and take the 5 km means at the peak cell
    sat_peak, fu_peak = {}, {}
    for v in ("v5", "v4"):
        sat = np.clip(raw[v], 0, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            fu = lu * por * (1 - sat)
        fu[dem_mask] = np.nan
        sat_agg = sat.astype(np.float32).copy(); sat_agg[dem_mask] = np.nan
        out.update({f"fu_mean_m_{v}": float(np.nanmean(fu)), f"fu_min_m_{v}": float(np.nanmin(fu)), f"fu_max_m_{v}": float(np.nanmax(fu))})
        sat_peak[v], fu_peak[v] = _to_5km(sat_agg, static["dem_info"], grid)[yi, xi], _to_5km(fu, static["dem_info"], grid)[yi, xi]
    if math.isnan(static["lu_5km"][yi, xi]) or math.isnan(fu_peak["v5"]): print(f"Ens {ens_str} event {event_num}: NaN Lu or Fu at the peak cell ({yi}, {xi})")

    # Fu and the static values are saved as text, as in the existing step 2 files
    out.update({"sat_at_peak_v5": float(sat_peak["v5"]), "sat_at_peak_v4": float(sat_peak["v4"]), "fu_at_peak_v5": f"{float(fu_peak['v5']):f}",
                "fu_at_peak_v4": f"{float(fu_peak['v4']):f}", "fumax_at_peak": f"{float(static['fumax_5km'][yi, xi]):f}",
                "lu_at_peak": f"{float(static['lu_5km'][yi, xi]):f}", "hc_at_peak": float(static["hc_5km"][yi, xi])})
    return out


def process_catchment_soil(ha_num, out_dir=None, members=None):
    """Run step 2 for one catchment: read its step 1 file in out_dir, save Catchment_X/DynamicSoilTings.csv.

    A catchment whose output exists is skipped. If the events of a member differ from the event CSV, the catchment is
    skipped. If a peak cell does not match the soil grid, the rest of that member's events are skipped (with a message).
    Defaults: config.OUT_DIR and config.ENSEMBLE_MEMBERS. Returns the output path, or None if the catchment was skipped.
    """
    out_dir, members, ha_num = out_dir or config.OUT_DIR, members or config.ENSEMBLE_MEMBERS, str(ha_num)
    outpath = f"{out_dir}Catchment_{ha_num}/DynamicSoilTings.csv"
    if os.path.exists(outpath):
        print(ha_num, ": Already exists"); return outpath
    name = config.CATCHMENT_LOOKUP_DICT[ha_num]
    poly = config.CATCHMENTS[config.CATCHMENTS['HA_NUM'] == ha_num].geometry.iloc[0]
    events = pd.read_pickle(os.path.join(out_dir, f"Catchment_{ha_num}", f"{name}.pkl"))
    static = load_static_soil(ha_num, poly)

    results = []
    for ens_str in members:

        # The step 1 events of this member must match the event CSV, which gives each event's start index
        csv = pd.read_csv(f"{config.RAINFALL_CSV_DIR}{name}_{ens_str}_full_events_with_event_nums.csv")
        ev = events[events['ens'] == ens_str].copy()
        if len(csv) != len(ev):
            print(f"Skipping HA {ha_num}: {len(csv)} events in the CSV, {len(ev)} from step 1 (Ens {ens_str})"); return None
        ev = ev.merge(csv[["event_num", "start_indices"]], on="event_num", how="left")
        for _, row in ev.iterrows():
            try: r = soil_state_at_event(row, ens_str, static, poly)
            except PeakCellMismatch as e:
                print(f"Ens {ens_str}: peak cell mismatch, rest of member skipped ({e})"); break
            if r is not None: results.append(r)
    pd.DataFrame(results).to_csv(outpath, index=False)
    return outpath
