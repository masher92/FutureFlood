# ================================================================
# Aggregate the 30 m flood model results (one GeoTIFF per event) to flooded area and volume on the 5 km UKCP grid.
# The notebook Aggregate_pluvial_results_to_5km and the script of the same name both call these functions.
# ================================================================
import glob, os, re, sys
from collections import defaultdict
import numpy as np
import xarray as xr
import rioxarray as rxr
from rasterio.transform import from_bounds
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../2_ProcessEvents'))
import config

THRESHOLDS = ["10cm", "30cm"]
GRID_5KM_FILE = config.LA_FF + "UKCP_rainfall/5km/Ens_01/bc_pr_rcp85_land-cpm_uk_5km_01_1hr_19901201-19911130.nc"   # any file on the 5 km grid


def extract_event_number(filename):
    """Event number from a file name such as res_23_1993_123_Ens07_binary_10cm.tif (→ 123), or None."""
    match = re.search(r'_(\d+)_Ens\d+_(?:binary|filtered)_', filename)
    return int(match.group(1)) if match else None


def catchments_in_tifs(tifs_dir=None):
    """The catchment numbers (str) that have a folder EnsXX_<HA_NUM> in tifs_dir (default config.FLOOD_TIFS_DIR)."""
    return sorted({m.group(1) for f in os.listdir(tifs_dir or config.FLOOD_TIFS_DIR) if (m := re.search(r'Ens\d+_(.+)', f))})


def output_paths(ha_num, ens, thr, out_root=None):
    """Paths of the area and volume NetCDF files of one catchment, member and threshold."""
    d = os.path.join(out_root or config.FLOOD_ROOT, f"Catchment_{ha_num}", f"Ens{ens}_{ha_num}", thr)
    return [os.path.join(d, f"flooded_{kind}_5km_total_Ens{ens}_{ha_num}_{thr}.nc") for kind in ("area", "volume")]


def all_outputs_exist(ha_num, members=None, thresholds=THRESHOLDS, out_root=None):
    return all(os.path.exists(p) for ens in (members or config.ENSEMBLE_MEMBERS) for thr in thresholds for p in output_paths(ha_num, ens, thr, out_root))


def iter_event_tifs(ha_num, data_kind, members, thresholds, tifs_dir):
    """Yield one dict per event tif in tifs_dir/EnsXX_<HA_NUM>/<data_kind>/<threshold>/ (data_kind "binary" or "filtered")."""
    if data_kind not in {"binary", "filtered"}: raise ValueError(f"Unsupported data_kind={data_kind}")
    for ens in members:
        ens_name = f"Ens{ens}_{ha_num}"
        for thr in thresholds:
            tif_paths = sorted(glob.glob(os.path.join(tifs_dir, ens_name, data_kind, thr, "*.tif")))
            if not tif_paths: print(f"[WARN] No files found: {os.path.join(tifs_dir, ens_name, data_kind, thr)}")
            for p in tif_paths:
                event_num = extract_event_number(os.path.basename(p))
                if event_num is None: print(f"[WARN] Could not extract event number from: {os.path.basename(p)}"); continue
                yield {"ha_num": ha_num, "ensemble": ens_name, "threshold": thr, "data_kind": data_kind, "path": p, "event_num": event_num}


def load_5km_grid():
    """The 5 km grid: its x and y coordinates, sizes and affine transform."""
    ds = xr.open_dataset(GRID_5KM_FILE)
    x5, y5 = ds["projection_x_coordinate"], ds["projection_y_coordinate"]
    nx, ny, dx, dy = x5.size, y5.size, float(abs(x5[1] - x5[0])), float(abs(y5[1] - y5[0]))
    transform = from_bounds(float(x5.min() - dx / 2), float(y5.min() - dy / 2), float(x5.max() + dx / 2), float(y5.max() + dy / 2), nx, ny)
    return x5, y5, nx, ny, transform


def _read_30m(fp):
    """One 30 m flood raster, in British National Grid, with its valid positive pixels: (raster, flat values, mask, x, y)."""
    r = rxr.open_rasterio(fp, chunks={"x": 2000, "y": 2000}).squeeze()
    if r.rio.crs is None or r.rio.crs.to_string() != "EPSG:27700": r = r.rio.reproject("EPSG:27700")
    xx, yy = np.meshgrid(r.x.values, r.y.values)
    flat = r.values.ravel()
    mask = r.notnull().values.ravel() & (flat > 0)
    return r, flat, mask, xx.ravel()[mask], yy.ravel()[mask]


def _cell_index(x, y, x5, y5, nx, ny):
    """The 5 km cell of each 30 m pixel centre, from the cell edges: (linear index, in-grid mask)."""
    x5a, y5a = np.asarray(x5.values), np.asarray(y5.values)
    dx5, dy5 = float(abs(x5a[1] - x5a[0])), float(abs(y5a[1] - y5a[0]))
    ix = np.floor((x - (np.min(x5a) - dx5 / 2)) / dx5) if x5a[1] > x5a[0] else np.floor(((np.max(x5a) + dx5 / 2) - x) / dx5)
    iy = np.floor((y - (np.min(y5a) - dy5 / 2)) / dy5) if y5a[1] > y5a[0] else np.floor(((np.max(y5a) + dy5 / 2) - y) / dy5)
    ix, iy = ix.astype(np.int64), iy.astype(np.int64)
    in_grid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return iy[in_grid] * nx + ix[in_grid], in_grid


def process_single_event_area(binary_file, x5, y5, nx, ny, qa_out_tif=None):
    """Flooded area (km²) in each 5 km cell for one event: the number of flooded 30 m pixels × the pixel area.

    qa_out_tif: optional path of a 30 m raster that shows the 5 km cell given to each flooded pixel (−1 elsewhere), for checking.
    """
    flood, flat, mask, x, y = _read_30m(binary_file)
    if x.size == 0: return np.zeros((ny, nx), dtype=np.float32)
    idx, in_grid = _cell_index(x, y, x5, y5, nx, ny)
    if idx.size == 0: return np.zeros((ny, nx), dtype=np.float32)
    if qa_out_tif is not None:
        qa_flat = np.full(flat.shape, -1, dtype=np.int32); qa_flat[np.where(mask)[0][in_grid]] = idx.astype(np.int32)
        qa = xr.DataArray(qa_flat.reshape(flood.shape), coords=flood.coords, dims=flood.dims).rio.write_crs(flood.rio.crs)
        qa.rio.write_transform(flood.rio.transform(), inplace=True)
        os.makedirs(os.path.dirname(qa_out_tif), exist_ok=True); qa.rio.to_raster(qa_out_tif)
    xres, yres = flood.rio.resolution()
    return np.bincount(idx, minlength=nx * ny).reshape(ny, nx).astype(np.float32) * ((abs(xres) * abs(yres)) / 1e6)


def process_single_event_volume(depth_file, x5, y5, nx, ny):
    """Flooded volume (m³) in each 5 km cell for one event: the sum of depth (m) × pixel area (m²) over the positive depths."""
    depth, flat, mask, x, y = _read_30m(depth_file)
    if x.size == 0: return np.zeros((ny, nx), dtype=np.float32)
    vals = flat[mask].astype(np.float64)
    idx, in_grid = _cell_index(x, y, x5, y5, nx, ny)
    if idx.size == 0: return np.zeros((ny, nx), dtype=np.float32)
    xres, yres = depth.rio.resolution()
    return np.bincount(idx, weights=vals[in_grid] * abs(xres) * abs(yres), minlength=nx * ny).reshape(ny, nx).astype(np.float32)


def save_5km_array_as_geotiff(array_2d, x_coords, y_coords, transform, out_path):
    """Save one 2-D (y, x) array on the 5 km grid as a GeoTIFF (for comparison in QGIS)."""
    da = xr.DataArray(array_2d, coords={"y": y_coords, "x": x_coords}, dims=("y", "x")).rio.write_crs("EPSG:27700")
    da.rio.write_transform(transform, inplace=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True); da.astype("float32").rio.to_raster(out_path)


def _to_dataset(stack, event_nums, var, long_name, units, x5, y5, transform):
    """Stack of 5 km arrays (event, y, x) → NetCDF-ready Dataset with coordinates, CRS and attributes."""
    ds = xr.Dataset({var: (("event", "projection_y_coordinate", "projection_x_coordinate"), stack), "event_num": ("event", event_nums)},
                    coords={"event": event_nums, "projection_x_coordinate": x5, "projection_y_coordinate": y5})
    for ax in ("x", "y"):
        ds[f"projection_{ax}_coordinate"].attrs.update({"standard_name": f"projection_{ax}_coordinate", "long_name": f"{ax} coordinate of British National Grid projection", "units": "m"})
    ds["event_num"].attrs["long_name"] = ds["event"].attrs["long_name"] = "event number"
    ds = ds.rio.set_spatial_dims(x_dim="projection_x_coordinate", y_dim="projection_y_coordinate")
    ds.rio.write_transform(transform, inplace=True); ds.rio.write_crs("EPSG:27700", inplace=True); ds.rio.write_coordinate_system(inplace=True)
    ds[var].attrs.update({"long_name": long_name, "units": units})
    return ds


def aggregate_catchment(ha_num, members=None, thresholds=THRESHOLDS, tifs_dir=None, out_root=None, qa_index_events=0, qa_output_events=0):
    """Aggregate every event of one catchment to the 5 km grid, and save one area and one volume file per member and threshold.

    Area comes from the binary tifs, volume from the filtered depth tifs. Files that exist are skipped.
    qa_index_events / qa_output_events: for the first N events of each member and threshold, also write the 30 m cell-index
    raster (in <catchment>/qa/) and the 5 km area and volume GeoTIFFs (in <catchment>/qa_output_tif/), for checking in QGIS.
    Defaults: config.ENSEMBLE_MEMBERS, config.FLOOD_TIFS_DIR and config.FLOOD_ROOT.
    """
    members, tifs_dir, out_root, ha_num = members or config.ENSEMBLE_MEMBERS, tifs_dir or config.FLOOD_TIFS_DIR, out_root or config.FLOOD_ROOT, str(ha_num)
    out_dir = os.path.join(out_root, f"Catchment_{ha_num}")
    x5, y5, nx, ny, transform = load_5km_grid()

    # Binary (area) and filtered depth (volume) tifs; each binary event must have its depth file
    binary = list(iter_event_tifs(ha_num, "binary", members, thresholds, tifs_dir))
    depth = {(i["ensemble"], i["threshold"], i["event_num"]): i for i in iter_event_tifs(ha_num, "filtered", members, thresholds, tifs_dir)}
    if not binary or not depth: raise ValueError(f"No binary or filtered depth tif files found for HA_NUM={ha_num}")
    by_member = defaultdict(list)
    for i in binary: by_member[i["ensemble"]].append(i)

    # ----------------------------------------------------------------
    # Each member and threshold: aggregate all its events, then save the two stacks
    # ----------------------------------------------------------------
    for ens_name in sorted(by_member):
        ens = ens_name.split("_")[0][3:]
        for thr in thresholds:
            events = sorted([e for e in by_member[ens_name] if e["threshold"] == thr], key=lambda e: e["event_num"])
            if not events: print(f"[WARN] No events for {ens_name} threshold {thr}"); continue
            area_fp, volume_fp = output_paths(ha_num, ens, thr, out_root)
            if os.path.exists(area_fp) and os.path.exists(volume_fp): print(f"[SKIP] Outputs already exist for {ens_name} | {thr}"); continue
            print(f"[{ens_name} | {thr}] {len(events)} events")
            areas, volumes = [], []
            for n, e in enumerate(events):
                key = (ens_name, thr, e["event_num"])
                if key not in depth: raise ValueError(f"Missing filtered depth tif for {ens_name}, {thr}, event={e['event_num']}")
                qa_tif = os.path.join(out_dir, "qa", ens_name, thr, f"qa_5km_cell_index_{ens_name}_{thr}_event_{e['event_num']:03d}.tif") if n < qa_index_events else None
                areas.append(process_single_event_area(e["path"], x5, y5, nx, ny, qa_out_tif=qa_tif))
                volumes.append(process_single_event_volume(depth[key]["path"], x5, y5, nx, ny))
                if n < qa_output_events:
                    for kind, arr in (("area", areas[-1]), ("volume", volumes[-1])):
                        save_5km_array_as_geotiff(arr, x5.values, y5.values, transform, os.path.join(out_dir, "qa_output_tif", ens_name, thr, f"flooded_{kind}_5km_{ens_name}_{thr}_event_{e['event_num']:03d}.tif"))
            event_nums = np.array([e["event_num"] for e in events], dtype=np.int32)
            os.makedirs(os.path.dirname(area_fp), exist_ok=True)
            _to_dataset(np.stack(areas), event_nums, "flooded_area_5km_km2", "Total flooded area per 5km grid cell", "km2", x5, y5, transform).to_netcdf(area_fp)
            _to_dataset(np.stack(volumes), event_nums, "flooded_volume_5km_m3", "Total flooded volume per 5km grid cell", "m3", x5, y5, transform).to_netcdf(volume_fp)
            print(f"Saved {len(events)} events to {os.path.dirname(area_fp)}")
