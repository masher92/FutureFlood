# ----------------------------------------------------------------
# Aggregate the 30 m flood results to the 5 km grid for many catchments (batch version of the notebook of the same name).
# The logic is in AggregationFunctions.aggregate_catchment; this script only chooses the catchments.
#
# Usage (from AggregatePluvialFloodResults/):  python Aggregate_pluvial_results_to_5km.py            every incomplete catchment
#                                              python Aggregate_pluvial_results_to_5km.py 23 40 105  only these catchments
# Input tifs: config.FLOOD_TIFS_DIR; outputs: config.FLOOD_ROOT.
# ----------------------------------------------------------------
import sys
from AggregationFunctions import aggregate_catchment, catchments_in_tifs, all_outputs_exist

catchments = sys.argv[1:] or [c for c in catchments_in_tifs() if not all_outputs_exist(c)]
print(f"{len(catchments)} catchments to process: {catchments}")
for ha_num in catchments: aggregate_catchment(ha_num)
