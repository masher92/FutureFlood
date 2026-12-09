# ----------------------------------------------------------------
# Step 1 for many catchments (batch version of 1.ProcessingCatchments).
# The logic is in ProcessingFunctions.process_catchment; this script only chooses the catchments.
#
# Usage (from 2_ProcessEvents/):  python process.py            all catchments with flood results
#                               python process.py 23 40 105  only these catchments
# Paths and the model version come from config.py.
# ----------------------------------------------------------------
import sys
from ProcessingFunctions import process_catchment, catchments_with_flood_output

catchments = sys.argv[1:] or catchments_with_flood_output()
for catchment_num in catchments:
    process_catchment(catchment_num)
