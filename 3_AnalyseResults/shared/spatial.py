import os, sys
import numpy as np
import pandas as pd
import geopandas as gpd
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../2_ProcessEvents'))  # find config.py from any working directory
from config import REGIONS_SHP, CATCHMENTS, CLUSTER_COL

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


# ── Regular blocks (e.g. 25-30 km) for mapping event statistics ───────────────────────────────────────────────────
# Spatial scales for the epoch-change maps: the columns that name one spatial unit
SCALES = {"block": ["gx", "gy"], "region": ["geo_region"], "catchment": ["catchment_num"]}

def area_stats(df, val, scale="block", thresholds=(), per="member", mean_above=None, per_area=False, both_epochs=True, base="1990-2020",
               fut="2050-2080", block=25_000, min_events=10, yrs=30, x="rainpeak_x_coord", y="rainpeak_y_coord", ens="ens_num", epoch="epoch"):
    """Per spatial unit and epoch: events/yr ("freq"), mean and max of val, and events/yr above each threshold ("freq_sev"; "n_sev" holds
    the epoch totals; "count_sev" the counts per unit). scale: "block" (block x block m squares, indexed gx, gy), "region" (geo_region) or "catchment" (catchment_num).
    per="member": events/yr of one ensemble member (the member mean); per="total": all members added together. mean_above: average only
    events with val above it. per_area: events/yr per 1000 km2 of the unit. Units need min_events in the baseline (and future, if both_epochs)."""
    if scale not in SCALES or per not in ("member", "total"): raise ValueError(f"scale must be one of {list(SCALES)}, per 'member' or 'total'")
    d = df[df[epoch].isin([base, fut])].dropna(subset=[val]).copy()
    if scale == "block": d = d.dropna(subset=[x, y]); d["gx"], d["gy"] = (d[x] // block) * block + block / 2, (d[y] // block) * block + block / 2  # block centres
    keys, cols = SCALES[scale] + [epoch], [base, fut]; d = d.dropna(subset=keys)
    exposure = yrs * (d.groupby(epoch)[ens].nunique().reindex(cols) if per == "member" else 1)  # years (x members) per epoch
    g = d.groupby(keys)[val].agg(["count", "mean", "max"]).unstack(epoch)
    ok_base, ok_fut = g["count"][base].fillna(0) >= min_events, g["count"][fut].fillna(0) >= min_events
    keep = (ok_base & ok_fut) if both_epochs else ok_base
    area = unit_area_km2(scale, block) / 1000 if per_area else 1  # in units of 1000 km2
    if isinstance(area, pd.Series): area = area.reindex(g.index)
    def rate(cnt): return cnt.div(exposure, axis=1).div(area, axis=0).loc[keep]
    mean = g["mean"] if mean_above is None else d[d[val] > mean_above].groupby(keys)[val].mean().unstack(epoch).reindex(g.index)
    out = {"freq": rate(g["count"].reindex(columns=cols).fillna(0)), "mean": mean.reindex(columns=cols).loc[keep],
           "max": g["max"].reindex(columns=cols).loc[keep], "freq_sev": {}, "n_sev": {}, "count_sev": {}}
    for thr in thresholds:
        cnt = d[d[val] > thr].groupby(keys).size().unstack(epoch).reindex(index=g.index, columns=cols).fillna(0)
        out["freq_sev"][thr], out["n_sev"][thr], out["count_sev"][thr] = rate(cnt), cnt.sum(), cnt.loc[keep]  # totals are before the keep mask
    return out

def area_shapes(scale):
    """Polygons for scale "region" (indexed geo_region) or "catchment" (indexed catchment_num): pass as shapes= to plotting.change_maps."""
    if scale == "region": return gpd.read_file(REGIONS_SHP).set_index("geo_region")[["geometry"]].to_crs(27700)
    if scale == "catchment": return CATCHMENTS.set_index("HA_NUM")[["geometry"]].rename_axis("catchment_num").to_crs(27700)
    raise ValueError("area_shapes: scale must be 'region' or 'catchment' (blocks use block_grid)")

def unit_area_km2(scale, block=25_000):
    """Area of each spatial unit in km2 (a constant for blocks)."""
    return block ** 2 / 1e6 if scale == "block" else area_shapes(scale).geometry.area / 1e6

def block_grid(df, block, x="rainpeak_x_coord", y="rainpeak_y_coord"):
    """Block centres covering every event, padded by one empty block: pass as grid= to plotting.block_map / change_maps."""
    gx, gy = (df[x].dropna() // block) * block + block / 2, (df[y].dropna() // block) * block + block / 2
    return np.arange(gx.min() - block, gx.max() + 1.5 * block, block), np.arange(gy.min() - block, gy.max() + 1.5 * block, block)


# ----------------------------------------------------------------
# Spatial units for per-place statistics
# ----------------------------------------------------------------

UNIT_KEYS = {"block": ["gx", "gy"], "cell": ["gx", "gy"], "region": ["geo_region"], "catchment": ["catchment_num"], "cluster": [CLUSTER_COL]}

def add_unit(df, scale, block=25_000, x="rainpeak_x_coord", y="rainpeak_y_coord"):
    """Add the unit of each event for `scale` and return (df, keys). "block": block x block m squares and "cell": the 5 km cell,
    both as square centres gx, gy (draw with plotting.area_map and block_grid); "region", "catchment", "cluster": their own columns."""
    if scale not in UNIT_KEYS: raise ValueError(f"scale must be one of {list(UNIT_KEYS)}")
    df = df.copy()
    if scale in ("block", "cell"):
        size = 5_000 if scale == "cell" else block
        df["gx"], df["gy"] = (df[x] // size) * size + size / 2, (df[y] // size) * size + size / 2
    return df, UNIT_KEYS[scale]


# ----------------------------------------------------------------
# Places for group comparisons: cities, ITL2 regions, and the area of each group
# ----------------------------------------------------------------

CITIES = {"Norwich": (1.2974, 52.6309), "Leeds": (-1.5491, 53.8008), "Inverness": (-4.2247, 57.4778)}   # (lon, lat)

def add_places(df, kind, names=None, radius=25_000):
    """Add a column `kind` with the place of each event, and keep only events in a place.
    kind "city": events within `radius` m of each city in `names` (a dict name -> (lon, lat); default CITIES).
    kind "itl2": events in the ITL2 regions listed in `names` (ITL221NM values). Returns (df, area_km2 of each place)."""
    import geopandas as gpd
    from pyproj import Transformer
    if kind == "city":
        to_bng = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
        parts = []
        for name, (lon, lat) in (names or CITIES).items():
            cx, cy = to_bng.transform(lon, lat)
            parts.append(df[np.hypot(df.rainpeak_x_coord - cx, df.rainpeak_y_coord - cy) <= radius].assign(city=name))
        out = pd.concat(parts)
        return out, pd.Series(np.pi * radius ** 2 / 1e6, index=list((names or CITIES)))
    if kind == "itl2":
        from config import ITL2_SHP
        reg = gpd.read_file(ITL2_SHP).to_crs(27700)
        reg = reg[reg.ITL221NM.isin(names)][["ITL221NM", "geometry"]].rename(columns={"ITL221NM": "itl2"})
        cells = df[["rainpeak_x_coord", "rainpeak_y_coord"]].drop_duplicates()
        cells = gpd.GeoDataFrame(cells, geometry=gpd.points_from_xy(cells.rainpeak_x_coord, cells.rainpeak_y_coord), crs=27700)
        tagged = gpd.sjoin(cells, reg, how="inner", predicate="within")[["rainpeak_x_coord", "rainpeak_y_coord", "itl2"]]
        return df.merge(tagged, on=["rainpeak_x_coord", "rainpeak_y_coord"]), reg.set_index("itl2").geometry.area / 1e6
    raise ValueError("kind must be 'city' or 'itl2'")

def group_area_km2(col):
    """Area (km²) of each group of a GROUPS column: clusters from the 5 km cluster map (25 km² per cell), regions from their shapes."""
    if col == CLUSTER_COL:
        from config import CLUSTER_MAP
        return pd.read_pickle(CLUSTER_MAP)[CLUSTER_COL].value_counts().sort_index() * 25.0
    if col == "geo_region": return area_shapes("region").geometry.area / 1e6
    return None
