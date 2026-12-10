# ORFS design config: the d = 19 decoder without its trunk layers (synthesis
# only). decoder_top keeps the control, the embedding, the marker delay
# chains, the head, INT->FP32, the GRU and the readout; conv_layer is the
# blackbox of rtl/conv_layer_stub.sv. Use the make target synth.
export PLATFORM        = asap7
export CORNER          = TC
export DESIGN_NAME     = decoder_top
export DESIGN_NICKNAME = d19_rest

export SYNTH_HDL_FRONTEND = slang
export VERILOG_FILES   = $(filter-out %/surface/conv_layer.sv %/asic_layer.sv,$(shell cat $(CASCADE_ASIC_TREE)/synth.f)) \
                         $(CASCADE_ASIC_DIR)/rtl/conv_layer_stub.sv
export VERILOG_DEFINES = $(addprefix -D,$(shell cat $(CASCADE_ASIC_TREE)/defines.txt)) -DSYNTHESIS
export SDC_FILE        = $(CASCADE_ASIC_DIR)/orfs/constraint.sdc
export ABC_CLOCK_PERIOD_IN_PS = $(CASCADE_CLOCK_PERIOD_PS)
export SYNTH_MEMORY_MAX_BITS = 1000000
# gru_cell has loops of more than 4,000 iterations at elaboration.
export SYNTH_SLANG_ARGS = --unroll-limit=1000000
