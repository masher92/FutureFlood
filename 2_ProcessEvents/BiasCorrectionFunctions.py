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
#
# Checks of the raw hourly rainfall (Diagnostics/EffectOfBCArtefacts): event_raw_peaks reads the raw rainfall at the peak cell and
# hour of each event, and scan_raw_hourly counts the extreme hours of all land cells in the raw data of one member.
# scan_daily_max compares the change of the annual maximum day in the raw and in the corrected data: does the correction keep the change of the extremes?
# scan_ratio_histogram counts all wet land cell-days in 2D histograms of the daily total against the corrected / raw ratio, to see whether
# the bad days are a separate population and where the limit between them and the normal days is.
# ----------------------------------------------------------------
import glob, os
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
from config import BC_DAILY_ROOT, UKCP_PR_ROOT, BC_CHECK_DIR, RAIN_CUBE_ROOT

FIRST_YEAR, LAST_YEAR = 1991, 2080   # hydrological years in the corrected daily file (Dec 1990 - Nov 2080)
BAD_RATIO, BAD_MIN = 10, 20          # a bad day: corrected total > BAD_RATIO x raw total and > BAD_MIN mm
SUSPECT_RATIO = 3                    # days saved by the scan: corrected > SUSPECT_RATIO x raw and > BAD_MIN mm (so other limits can be tested)
COUNT_LIMITS = [100, 300, 1000]      # mm/day: yearly counts of land cell-days above each limit, for raw and corrected data
FILL_LIMIT = 1e10                    # values above this in the corrected daily file are fill values (sea cells)
HOURLY_LIMITS = [20, 30, 50, 70, 100, 130]   # mm/hr: yearly counts of raw land cell-hours above each limit
RAW_HOURLY_YEARS = list(range(1991, 2021)) + list(range(2051, 2081))   # hydrological years of the raw hourly scan (the two epochs)
TOTAL_EDGES = np.logspace(-2, 6, 161)   # mm/day: bins of the daily total in the ratio histograms (20 per factor of 10)
RATIO_EDGES = np.logspace(-3, 6, 181)   # bins of the corrected / raw ratio in the ratio histograms (20 per factor of 10)
RAW_WET = 0.01                         # mm/day: smallest raw total in the ratio histograms (below it the ratio has no meaning)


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


# ----------------------------------------------------------------
# Raw hourly rainfall: at the peak of each event, and the extreme hours of all land cells
# ----------------------------------------------------------------

def raw_hourly_file(ens, year, month):
    """Path of the raw CPM hourly file of one calendar month (720 hours of the 360-day calendar)."""
    return f"{UKCP_PR_ROOT}Hourly/5km/Ens_{ens}/pr_rcp85_land-cpm_uk_5km_{ens}_1hr_{year}{month:02d}01-{year}{month:02d}30.nc"


def bc_hourly_file(ens, year, month):
    """Path of the bias-corrected hourly file of one calendar month, which the events were found in."""
    return f"{RAIN_CUBE_ROOT}{ens}/bc_pr_rcp85_land-cpm_uk_5km_{ens}_1hr_{year}{month:02d}01-{year}{month:02d}30.nc"


def event_raw_peaks(events):
    """For each event, at its peak cell and on the day of its peak hour (rainfall_peak_day):
    raw_peak and bc_peak (raw and corrected rainfall in the peak hour, mm/hr), raw_day and bc_day (raw and corrected totals of the day, mm).
    bc_peak must equal rainpeak_peak_value, and raw_peak x bc_day / raw_day must equal bc_peak: both test that the times and cells match.
    Returns the event keys and these columns."""
    xs, ys = grid()
    xi, yi = pd.Series(np.arange(len(xs)), index=xs), pd.Series(np.arange(len(ys)), index=ys)
    t = events['rainfall_peak_day']
    ev = events[['catchment_num', 'ens', 'event_num']].assign(
        year=[d.year for d in t], month=[d.month for d in t], day=[d.day for d in t], hour=[d.hour for d in t],
        ix=xi[events['rainpeak_x_coord']].values, iy=yi[events['rainpeak_y_coord']].values)
    ev['day_index'] = day_index(ev.year + (ev.month == 12), ev.month, ev.day)
    out = []
    for (ens, year, month), g in ev.groupby(['ens', 'year', 'month']):
        raw_f, bc_f = netCDF4.Dataset(raw_hourly_file(ens, year, month)), netCDF4.Dataset(bc_hourly_file(ens, year, month))
        bc_daily = netCDF4.Dataset(f"{BC_DAILY_ROOT}{ens}/1991_2080.nc")
        for r in g.itertuples():

            # The 24 hours of the peak day at the peak cell (the raw file has an ensemble_member dimension first)
            h0 = (r.day - 1) * 24
            raw = np.asarray(raw_f['pr'][0, h0:h0 + 24, r.iy, r.ix])
            out.append((r.catchment_num, r.ens, r.event_num, raw[r.hour], float(bc_f['pr'][h0 + r.hour, r.iy, r.ix]),
                        raw.sum(), float(bc_daily['pr'][r.day_index, r.iy, r.ix]) * 24))
        for f in (raw_f, bc_f, bc_daily):
            f.close()
    return pd.DataFrame(out, columns=['catchment_num', 'ens', 'event_num', 'raw_peak', 'bc_peak', 'raw_day', 'bc_day'])


def scan_raw_hourly(ens, years=RAW_HOURLY_YEARS):
    """Extreme hours of the raw CPM hourly rainfall over all land cells of one member, independent of the event selection and of the
    bias correction. Saves and returns a dict: 'land' (mask), 'years', 'annual_max' (array years x land cells, mm/hr) and 'counts'
    (one row per year: land cell-hours above each HOURLY_LIMITS value)."""
    out_fp = f"{BC_CHECK_DIR}raw_hourly_{ens}.pkl"
    if os.path.exists(out_fp):
        return pd.read_pickle(out_fp)
    land = np.isfinite(bc_daily_year(ens, FIRST_YEAR)).all(0)

    # The years done so far are saved after each year (out_fp + ".part"), so a stopped scan continues where it stopped
    part_fp = out_fp + ".part"
    annual_max, counts = pd.read_pickle(part_fp) if os.path.exists(part_fp) else ([], [])
    for hy in years[len(counts):]:
        mx, row = np.zeros(land.sum(), dtype='float32'), {'ens': ens, 'hydro_year': hy, **{f'over_{lim}': 0 for lim in HOURLY_LIMITS}}

        # A hydrological year: December of the year before, then January to November
        for year, month in [(hy - 1, 12)] + [(hy, m) for m in range(1, 12)]:
            with netCDF4.Dataset(raw_hourly_file(ens, year, month)) as d:
                v = np.asarray(d['pr'][0])[:, land]
            mx = np.maximum(mx, v.max(0))
            for lim in HOURLY_LIMITS:
                row[f'over_{lim}'] += int((v > lim).sum())
        annual_max.append(mx); counts.append(row)
        pd.to_pickle((annual_max, counts), part_fp)
    result = {'land': land, 'years': list(years), 'annual_max': np.array(annual_max), 'counts': pd.DataFrame(counts)}
    os.makedirs(BC_CHECK_DIR, exist_ok=True)
    pd.to_pickle(result, out_fp)
    os.remove(part_fp)
    return result


def scan_daily_max(ens, years=RAW_HOURLY_YEARS):
    """Annual maximum daily total (mm/day) of every land cell in the raw and in the corrected data of one member, in the two epochs.
    The bad days (BAD_RATIO, BAD_MIN) are left out of both, so the result shows the correction of the normal days only.
    Saves and returns a dict: 'land' (mask), 'years', 'raw_max' and 'bc_max' (arrays years x land cells), 'bad_days' (per year)."""
    out_fp = f"{BC_CHECK_DIR}daily_max_{ens}.pkl"
    if os.path.exists(out_fp):
        return pd.read_pickle(out_fp)
    land, raw_max, bc_max, n_bad = None, [], [], []
    for hy in years:
        bc, raw = bc_daily_year(ens, hy), raw_daily_year(ens, hy)
        if land is None: land = np.isfinite(bc).all(0)
        bc, raw = bc[:, land], raw[:, land]

        # Leave the bad days out of both data sets, so that the two maxima come from the same days
        bad = (bc > BAD_RATIO * raw) & (bc > BAD_MIN)
        raw_max.append(np.where(bad, 0, raw).max(0)); bc_max.append(np.where(bad, 0, bc).max(0)); n_bad.append(int(bad.sum()))
    result = {'land': land, 'years': list(years), 'raw_max': np.array(raw_max, dtype='float32'), 'bc_max': np.array(bc_max, dtype='float32'), 'bad_days': n_bad}
    os.makedirs(BC_CHECK_DIR, exist_ok=True)
    pd.to_pickle(result, out_fp)
    return result


def scan_ratio_histogram(ens, years=RAW_HOURLY_YEARS):
    """Count all land cell-days of one member with a raw total of at least RAW_WET mm in two 2D histograms, one per epoch:
    the raw daily total against the corrected / raw ratio, and the corrected daily total against the ratio (bins TOTAL_EDGES, RATIO_EDGES;
    values outside the bins are put in the first or last bin). Days with less raw rain are only counted, as are those of them with a
    corrected total above BAD_MIN. Saves and returns a dict: 'total_edges', 'ratio_edges', and for each epoch ('1991-2020', '2051-2080')
    'raw' and 'bc' (counts, total bins x ratio bins), 'n_wet', 'n_dry' and 'n_dry_large'."""
    out_fp = f"{BC_CHECK_DIR}ratio_histogram_{ens}.pkl"
    if os.path.exists(out_fp):
        return pd.read_pickle(out_fp)
    nt, nr = len(TOTAL_EDGES) - 1, len(RATIO_EDGES) - 1
    result = {'total_edges': TOTAL_EDGES, 'ratio_edges': RATIO_EDGES}
    for ep in ['1991-2020', '2051-2080']:
        result[ep] = {'raw': np.zeros((nt, nr), dtype='int64'), 'bc': np.zeros((nt, nr), dtype='int64'), 'n_wet': 0, 'n_dry': 0, 'n_dry_large': 0}
    land = None
    for hy in years:
        bc, raw = bc_daily_year(ens, hy), raw_daily_year(ens, hy)
        if land is None: land = np.isfinite(bc).all(0)
        bc, raw = bc[:, land].ravel(), raw[:, land].ravel()
        r = result['1991-2020' if hy <= 2020 else '2051-2080']

        # Days with (almost) no raw rain: the ratio has no meaning, so they are only counted
        wet = raw >= RAW_WET
        r['n_dry'] += int((~wet).sum()); r['n_dry_large'] += int(((~wet) & (bc > BAD_MIN)).sum()); r['n_wet'] += int(wet.sum())

        # Bin index of each wet day, with values outside the bins put in the first or last bin
        ratio = bc[wet] / raw[wet]
        it = lambda v: np.clip(np.searchsorted(TOTAL_EDGES, v) - 1, 0, nt - 1)
        ir = np.clip(np.searchsorted(RATIO_EDGES, ratio) - 1, 0, nr - 1)
        np.add.at(r['raw'], (it(raw[wet]), ir), 1); np.add.at(r['bc'], (it(bc[wet]), ir), 1)
    os.makedirs(BC_CHECK_DIR, exist_ok=True)
    pd.to_pickle(result, out_fp)
    return result
