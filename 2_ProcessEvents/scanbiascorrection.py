# ----------------------------------------------------------------
# Scan the bias-corrected daily rainfall of many ensemble members (batch version of the scan in 7b.FlagBiasCorrectionArtefacts).
# The logic is in BiasCorrectionFunctions.scan_member; this script only chooses the members. Members already scanned are skipped.
#
# Usage (from 2_ProcessEvents/):  python scanbiascorrection.py           all 12 members
#                               python scanbiascorrection.py 01 08     only these members
# ----------------------------------------------------------------
import sys
from config import ENSEMBLE_MEMBERS
from BiasCorrectionFunctions import scan_member

for ens in sys.argv[1:] or ENSEMBLE_MEMBERS:
    suspects, counts = scan_member(ens)
    print(f"member {ens}: {len(suspects)} suspect cell-days, {counts.bad_days.sum()} bad cell-days")
