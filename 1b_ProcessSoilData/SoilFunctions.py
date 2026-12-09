import math
import numpy as np
import xarray as xr
import os, sys
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../2_ProcessEvents'))
from config import UKCP_5KM_GRID_FP

# Soil texture classes are 1–12 (USDA); counts are kept for 0–12
MAX_CLASS = 12


def grid_5km():
    """The centres and edges of the UKCP 5 km cells: (x, y, x_edges, y_edges)."""
    ds = xr.open_dataset(UKCP_5KM_GRID_FP)
    x, y = ds["projection_x_coordinate"].values, ds["projection_y_coordinate"].values
    xb, yb = ds["projection_x_coordinate_bnds"].values, ds["projection_y_coordinate_bnds"].values

    # The coordinates must be the cell centres, so that each 30 m pixel goes to the cell that contains its centre
    if not (np.allclose(x, xb.mean(axis=1)) and np.allclose(y, yb.mean(axis=1))):
        raise ValueError("The 5 km coordinates are not the centres of their bounds.")
    return x, y, np.append(xb[:, 0], xb[-1, 1]), np.append(yb[:, 0], yb[-1, 1])


def aggregate_to_5km(raster, agg_type="mean", chunk_rows=500):
    """
    Aggregate a large 30 m raster to the UKCP 5 km grid, a block of rows at a time, so the raster is never loaded whole.

    Each 30 m pixel goes to the 5 km cell that contains its centre (the cell edges come from the *_bnds variables
    of the UKCP file). NaN pixels and pixels outside the grid are left out.

    raster:     xarray.DataArray with x and y coordinates (OSGB, m).
    agg_type:   "mean" for continuous variables, or "mode" for classes (soil texture, 0–MAX_CLASS).
    chunk_rows: rows of the raster read at a time.

    Returns an xarray.Dataset on the 5 km grid: "aggregated_mean", or "mode" and "mode_proportion" (the share of the
    cell's valid pixels in the modal class).
    """
    if agg_type not in ("mean", "mode"): raise ValueError("agg_type must be 'mean' or 'mode'")
    x5, y5, x_edges, y_edges = grid_5km()
    nx, ny = len(x5), len(y5)
    n_cells = nx * ny
    x, y = raster["x"].values, raster["y"].values

    # Running totals of each 5 km cell: sum and count for the mean, or the count of each class for the mode
    sums, counts = np.zeros(n_cells), np.zeros(n_cells, dtype=np.int64)
    class_counts = np.zeros((MAX_CLASS + 1, n_cells), dtype=np.int64)

    for y_start in range(0, len(y), chunk_rows):
        y_chunk = y[y_start:y_start + chunk_rows]
        vals = raster.isel(y=slice(y_start, y_start + chunk_rows)).values.ravel()

        # The 5 km cell that contains the centre of each pixel
        ix = np.searchsorted(x_edges, np.tile(x, len(y_chunk)), side="right") - 1
        iy = np.searchsorted(y_edges, np.repeat(y_chunk, len(x)), side="right") - 1
        keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & ~np.isnan(vals)
        cell, vals = (iy * nx + ix)[keep], vals[keep]

        if agg_type == "mean":
            sums += np.bincount(cell, weights=vals, minlength=n_cells)
            counts += np.bincount(cell, minlength=n_cells)
        else:
            vals = vals.astype(np.int16)
            for c in range(MAX_CLASS + 1):
                class_counts[c] += np.bincount(cell[vals == c], minlength=n_cells)

    # ----------------------------------------------------------------
    # The mean, or the modal class and its share, of each cell
    # ----------------------------------------------------------------
    dims = ("projection_y_coordinate", "projection_x_coordinate")
    if agg_type == "mean":
        mean = np.full(n_cells, np.nan)
        mean[counts > 0] = sums[counts > 0] / counts[counts > 0]
        out = {"aggregated_mean": (dims, mean.reshape(ny, nx))}
    else:
        total, mode = class_counts.sum(axis=0), np.argmax(class_counts, axis=0)
        valid = total > 0
        mode_vals, mode_prop = np.full(n_cells, np.nan), np.full(n_cells, np.nan)
        mode_vals[valid] = mode[valid]
        mode_prop[valid] = class_counts[mode, np.arange(n_cells)][valid] / total[valid]
        out = {"mode": (dims, mode_vals.reshape(ny, nx)), "mode_proportion": (dims, mode_prop.reshape(ny, nx))}
    return xr.Dataset(out).assign_coords({"projection_x_coordinate": x5, "projection_y_coordinate": y5})


def soil_parameters_30m(soil_texture, hc_lookup, ep_lookup):
    """
    The Green-Ampt soil parameters of each 30 m pixel, from its USDA texture class. Mirrors LISFLOOD-FP
    Initialize_GrnAmpt_Soiltype() step for step, so the values are the ones the flood model used.

    soil_texture:         xarray.DataArray of texture classes (NaN where there is no soil data).
    hc_lookup, ep_lookup: texture class → Ks (cm/hr) and effective porosity (Rawls et al. 1983).

    Returns a dict of DataArrays: "hc" (Ks, cm/hr), "ep" (effective porosity), "lu" (effective depth, m) and
    "fumax" (the most water the soil can store, m).
    """
    def raster(values, name, units, source=None):
        r = soil_texture.copy(data=values)
        r.name = name
        r.rio.write_crs(soil_texture.rio.crs, inplace=True)
        r.attrs["units"] = units
        if source: r.attrs["source"] = source
        return r

    def lookup(table):
        out = np.full(soil_texture.shape, np.nan, dtype=np.float32)
        for usda_class, value in table.items():
            out[soil_texture.values == usda_class] = value
        return out

    hc = lookup(hc_lookup)
    ep = lookup(ep_lookup)

    # Lu as LISFLOOD-FP calculates it: Ks from cm/hr to mm/hr, then to m/s, then Lu = 4 · √(25.4 · 3.6) · √Ks.
    # (This is the same as Lu [m] = 0.06375 · √Ks [cm/hr].)
    ks_m_s = hc * 10.0 / (1000.0 * 3600.0)
    lu = 4.0 * math.sqrt(25.4 * 3.6) * np.sqrt(ks_m_s)

    return {"hc": raster(hc, "hydraulic_conductivity", "cm hr-1", "Rawls et al. (1983) lookup by USDA soil texture class"),
            "ep": raster(ep, "effective_porosity", "cm3 cm-3"),
            "lu": raster(lu, "effective_depth", "m", "LISFLOOD-FP Initialize_GrnAmpt_Soiltype(), Lu = 4*sqrt(25.4*3.6)*sqrt(Ks[m/s])"),
            "fumax": raster(ep * lu, "potential_capacity", "m", "IMDmax * Lu, texture only (LISFLOOD-FP Fumax)")}
