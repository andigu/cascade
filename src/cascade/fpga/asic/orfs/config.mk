# ORFS design config: one trunk conv_layer of the d = 19 surface decoder on ASAP7,
# whole (CASCADE_ASIC_TOP = asic_layer) or one block of the split (asic_rest,
# asic_dw_slice with CASCADE_ASIC_DW_C0, asic_monarch). CASCADE_ASIC_TREE is the
# output of port.sh. CASCADE_ASIC_DIR is fpga/asic. CASCADE_CLOCK_PERIOD_PS
# (environment) sets the clock of constraint.sdc and of ABC.
export PLATFORM        = asap7
# Typical corner (TT, 0.7 V, 25 C). The ASAP7 default of ORFS is BC (FF).
export CORNER          = TC
CASCADE_ASIC_TOP ?= asic_layer
CASCADE_ASIC_DW_C0 ?= 0
export DESIGN_NAME     = $(CASCADE_ASIC_TOP)
export DESIGN_NICKNAME = d19_$(CASCADE_ASIC_TOP)

export SYNTH_HDL_FRONTEND = slang
export VERILOG_FILES   = $(shell cat $(CASCADE_ASIC_TREE)/synth.f) \
                         $(addprefix $(CASCADE_ASIC_DIR)/rtl/,asic_dw_slice.sv asic_monarch.sv asic_rest.sv) \
                         $(CASCADE_ASIC_TREE)/rtl/surface/conv_layer_rest.sv
export VERILOG_DEFINES = $(addprefix -D,$(shell cat $(CASCADE_ASIC_TREE)/defines.txt)) \
                         -DASIC_LAYER=$(CASCADE_ASIC_LAYER) -DASIC_DW_C0=$(CASCADE_ASIC_DW_C0) -DASIC_FAKERAM \
                         -DASIC_FAKERAM_CELL=fakeram7_1r1w_400x64
export SDC_FILE        = $(CASCADE_ASIC_DIR)/orfs/constraint.sdc
export ABC_CLOCK_PERIOD_IN_PS = $(CASCADE_CLOCK_PERIOD_PS)
# The shift registers (skip FIFO, line buffers, skews) are arrays that Yosys
# infers as memories; they map to flops. Raise the guard that stops large ones.
export SYNTH_MEMORY_MAX_BITS = 1000000

export ADDITIONAL_LEFS = $(CASCADE_ASIC_DIR)/fakeram/fakeram7_1r1w_400x64.lef
export ADDITIONAL_LIBS = $(CASCADE_ASIC_DIR)/fakeram/fakeram7_1r1w_400x64.lib

export CORE_UTILIZATION ?= 55
export PLACE_DENSITY_LB_ADDON ?= 0.10
export MACRO_PLACE_HALO ?= 4 4
export TNS_END_PERCENT ?= 100
export SKIP_LAST_GASP ?= 1
