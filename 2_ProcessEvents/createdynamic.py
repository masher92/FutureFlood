# ----------------------------------------------------------------
# Step 2 for many catchments (batch version of 2.CreateDynamicSoilTings).
# The logic is in SoilStateFunctions.process_catchment_soil; this script only chooses the catchments.
#
# Usage (from 2_ProcessEvents/):  python createdynamic.py            all catchments with a step 1 file
#                               python createdynamic.py 23 40 105  only these catchments
# ----------------------------------------------------------------
import os, sys
import config
from SoilStateFunctions import process_catchment_soil

catchments = sys.argv[1:] or [c for c, name in config.CATCHMENT_LOOKUP_DICT.items() if os.path.exists(f"{config.OUT_DIR}Catchment_{c}/{name}.pkl")]
for catchment_num in catchments:
    process_catchment_soil(catchment_num)
