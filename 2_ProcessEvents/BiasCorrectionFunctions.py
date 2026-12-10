# ----------------------------------------------------------------
# Checks of the bias-corrected UKCP18 rainfall (step 7b and Diagnostics/BiasCorrectionArtefacts).
#
# The hourly rainfall of this project was made in two steps by its authors: (1) the daily rainfall was bias-corrected (SDM),
# (2) each corrected day was split into hours with the raw hourly shares. On some days in the projection years, step 1 gives a
# large total to a day when the raw model is nearly dry, and step 2 puts that total into the few hours with a trace of rain.
# See 3_AnalyseResults/Diagnostics/BiasCorrectionArtefacts.
#
# scan_member compares the raw and corrected daily totals of every land cell and day of one ensemble member. It saves the
# "suspect" days (corrected total > SUSPECT_RATIO x raw and > BAD_MIN mm) and yearly counts of extreme values in BC_CHECK_DIR.
# flag_events uses the suspect days to mark the events that include a bad day at their peak cell.
# ----------------------------------------------------------------
import glob, os
import numpy as np
import pandas as pd
import xarray as xr
from config import BC_DAILY_ROOT, UKCP_PR_ROOT, BC_CHECK_DIR

FIRST_YEAR, LAST_YEAR = 1991, 2080   # hydrological years in the corrected daily file (Dec 1990 - Nov 2080)
BAD_RATIO, BAD_MIN = 10, 20          # a bad day: corrected total > BAD_RATIO x raw total and > BAD_MIN mm
SUSPECT_RATIO = 3                    # days saved by the scan: corrected > SUSPECT_RATIO x raw and > BAD_MIN mm (so other limits can be tested)
COUNT_LIMITS = [100, 300, 1000]      # mm/day: yearly counts of land cell-days above each limit, for raw and corrected data
FILL_LIMIT = 1e10                    # values above this in the corrected daily file are fill values (sea cells)


def bc_daily_year(ens, hydro_year):
    """Corrected daily totals (mm/day) of one hydrological year, array (360, y, x). The file holds the daily mean rate in mm/hr
    (its units attribute says mm/day, but the split into hours multiplies the values by 24, and only then are the totals realistic)."""
    t0 = (hydro_year - FIRST_YEAR) * 360
    with xr.open_dataset(f"{BC_DAILY_ROOT}{ens}/1991_2080.nc") as d:
        v = d.pr.isel(time=slice(t0, t0 + 360)).values.squeeze()

    # Sea cells hold a fill value (about 1e37) that the file does not declare, so it is set to NaN here
    return np.where(v < FILL_LIMIT, v, np.nan) * 24


def raw_daily_year(ens, hydro_year):
    """Raw CPM daily totals (mm/day) of one hydrological year, array (360, y, x), from the 10-year raw daily files."""
    for f in glob.glob(f"{UKCP_PR_ROOT}Daily/5km/Ens_{ens}/*.nc"):
        first = int(os.path.basename(f).split('_')[-1][:4]) + 1
        if first <= hydro_year < first + 10:
            with xr.open_dataset(f) as d:
                t0 = (hydro_year - first) * 360
                return d.pr.isel(time=slice(t0, t0 + 360)).values.squeeze()
    raise FileNotFoundError(f"No raw daily file for member {ens}, hydrological year {hydro_year}")


def grid():
    """x and y coordinates of the 5 km grid of the corrected daily files."""
    with xr.open_dataset(f"{BC_DAILY_ROOT}01/1991_2080.nc") as d:
        return d.projection_x_coordinate.values, d.projection_y_coordinate.values


def day_index(hydro_year, month, day):
    """Day number from 1 Dec 1990 (0) in the 360-day calendar: the index of the day in the corrected daily file."""
    return (np.asarray(hydro_year) - FIRST_YEAR) * 360 + (np.asarray(month) % 12) * 30 + np.asarray(day) - 1


def scan_member(ens, years=range(FIRST_YEAR, LAST_YEAR + 1)):
    """Compare raw and corrected daily totals of every land cell and day of one member. Saves and returns (suspects, counts):
    suspects: one row per suspect cell-day (ens, day_index, hydro_year, x, y, raw, bc, ratio);
    counts: one row per year with the number of land cell-days, of bad days, and of raw / corrected days above COUNT_LIMITS.
    Land cells are those with a valid corrected value on every day of the first year (sea cells hold fill values)."""
    out_s, out_c = f"{BC_CHECK_DIR}suspect_days_{ens}.pkl", f"{BC_CHECK_DIR}yearly_counts_{ens}.pkl"
    if os.path.exists(out_s) and os.path.exists(out_c):
        return pd.read_pickle(out_s), pd.read_pickle(out_c)
    xs, ys = grid()
    land = None
    suspects, counts = [], []
    for hy in years:
        bc, raw = bc_daily_year(ens, hy), raw_daily_year(ens, hy)
        if land is None: land = np.isfinite(bc).all(0)

        # Suspect days: much more corrected rain than raw rain, and a large corrected total
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(raw > 0, bc / raw, np.inf)
        t, iy, ix = np.nonzero((bc > SUSPECT_RATIO * raw) & (bc > BAD_MIN) & land)
        suspects.append(pd.DataFrame({'ens': ens, 'day_index': (hy - FIRST_YEAR) * 360 + t, 'hydro_year': hy, 'x': xs[ix], 'y': ys[iy],
                                      'raw': raw[t, iy, ix], 'bc': bc[t, iy, ix], 'ratio': ratio[t, iy, ix]}))

        # Yearly counts over land cell-days
        bad = (bc > BAD_RATIO * raw) & (bc > BAD_MIN) & land
        row = {'ens': ens, 'hydro_year': hy, 'land_cell_days': int(land.sum()) * bc.shape[0], 'bad_days': int(bad.sum())}
        for lim in COUNT_LIMITS:
            row[f'raw_over_{lim}'], row[f'bc_over_{lim}'] = int(((raw > lim) & land).sum()), int(((bc > lim) & land).sum())
        row['raw_max'], row['bc_max'] = float(raw[:, land].max()), float(bc[:, land].max())
        counts.append(row)
    suspects, counts = pd.concat(suspects, ignore_index=True), pd.DataFrame(counts)
    os.makedirs(BC_CHECK_DIR, exist_ok=True)
    suspects.to_pickle(out_s); counts.to_pickle(out_c)
    return suspects, counts


def event_days(events):
    """One row per event and day (event keys, ens, day_index, peak cell x and y). The days run from the start hour over `length` hours."""
    start_hy = events.start_year + (events.start_month == 12)
    first_hour = day_index(start_hy, events.start_month, events.start_day) * 24 + events.start_hour
    last_hour = first_hour + events.length.clip(lower=1) - 1
    days = events[['catchment_num', 'ens', 'event_num', 'rainpeak_x_coord', 'rainpeak_y_coord']].copy()
    days['day_index'] = [list(range(a // 24, b // 24 + 1)) for a, b in zip(first_hour, last_hour)]
    return days.explode('day_index').astype({'day_index': int}).rename(columns={'rainpeak_x_coord': 'x', 'rainpeak_y_coord': 'y'})


def flag_events(events, suspects):
    """Add-on table: event keys, bc_max_ratio (largest corrected / raw ratio among the suspect days of the event at its peak cell;
    NaN if it has none) and bc_artefact (True if a day of the event at its peak cell is a bad day)."""
    keys = ['catchment_num', 'ens', 'event_num']
    days = event_days(events)
    hits = days.merge(suspects[['ens', 'day_index', 'x', 'y', 'bc', 'ratio']], on=['ens', 'day_index', 'x', 'y'], how='inner')
    hits['bad'] = (hits.ratio > BAD_RATIO) & (hits.bc > BAD_MIN)
    per_event = hits.groupby(keys).agg(bc_max_ratio=('ratio', 'max'), bc_artefact=('bad', 'any')).reset_index()
    out = events[keys].merge(per_event, on=keys, how='left')
    out['bc_artefact'] = out.bc_artefact.eq(True)
    return out
