# One clock on clk. CASCADE_CLOCK_PERIOD_PS (environment) sets the period in ps
# (default 1000). The inputs and outputs get 20 % of the period of external
# delay: every layer port is a register of the neighbour block or of the
# control chain.
set period [expr {[info exists ::env(CASCADE_CLOCK_PERIOD_PS)] ? $::env(CASCADE_CLOCK_PERIOD_PS) : 1000}]
create_clock -name clk -period $period [get_ports clk]
set_clock_uncertainty 10 [get_clocks clk]
set io [expr {0.2 * $period}]
set non_clk [delete_from_list [all_inputs] [get_ports clk]]
set_input_delay $io -clock clk $non_clk
set_output_delay $io -clock clk [all_outputs]
# The top level owns the hold timing of the port paths.
set_false_path -hold -from $non_clk
set_false_path -hold -to [all_outputs]
