# signoff.tcl: worst setup and hold of a routed run (6_final with its SPEF),
# inside ORFS (make ... run RUN_SCRIPT=signoff.tcl).
source $::env(SCRIPTS_DIR)/load.tcl
load_design 6_final.odb 6_final.sdc
read_spef $::env(RESULTS_DIR)/6_final.spef
report_worst_slack -max
report_worst_slack -min
report_tns
report_checks -path_delay max -format end -group_path_count 5
report_checks -path_delay min -format end -group_path_count 5
