# ----------------------------------------------------------------
# Scan the rainfall of many ensemble members for the bias-correction checks (batch version of the scans in 7b.FlagBiasCorrectionArtefacts
# and Diagnostics/EffectOfBCArtefacts). The logic is in BiasCorrectionFunctions; this script only chooses the members. For each member:
#   1. scan_member: raw and corrected daily totals of every land cell and day (step 7b);
#   2. event_raw_peaks: raw hourly rainfall at the peak cell and hour of each event;
#   3. scan_raw_hourly: extreme hours of the raw hourly rainfall of all land cells in the two epochs;
#   4. scan_daily_max: annual maximum day of all land cells, raw and corrected, without the bad days;
#   5. scan_ratio_histogram: 2D histograms of the daily total against the corrected / raw ratio, all wet land cell-days.
# Results already saved in BC_CHECK_DIR are loaded, not made again.
#
# Usage (from 2_ProcessEvents/):  python scanbiascorrection.py           all 12 members
#                               python scanbiascorrection.py 01 08     only these members
# ----------------------------------------------------------------
import os, sys
import pandas as pd
from config import ENSEMBLE_MEMBERS, BC_CHECK_DIR, OUT_DIR
from BiasCorrectionFunctions import scan_member, event_raw_peaks, scan_raw_hourly, scan_daily_max, scan_ratio_histogram

# The events of step 5 (all_catchments_with_topo.pkl): they have the peak cell and hour, and do not need step 8
events = pd.read_pickle(OUT_DIR + "all_catchments_with_topo.pkl")

for ens in sys.argv[1:] or ENSEMBLE_MEMBERS:
    suspects, counts = scan_member(ens)
    print(f"member {ens}: {len(suspects)} suspect cell-days, {counts.bad_days.sum()} bad cell-days", flush=True)
    fp = f"{BC_CHECK_DIR}event_raw_peaks_{ens}.pkl"
    if not os.path.exists(fp):
        event_raw_peaks(events[events.ens == ens]).to_pickle(fp)
    print(f"member {ens}: raw peaks of the events saved", flush=True)
    scan_raw_hourly(ens)
    print(f"member {ens}: raw hourly scan saved", flush=True)
    scan_daily_max(ens)
    print(f"member {ens}: annual maximum days saved", flush=True)
    scan_ratio_histogram(ens)
    print(f"member {ens}: ratio histograms saved", flush=True)
