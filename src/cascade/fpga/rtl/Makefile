# Simulation flow for the decoder RTL of every code. DESIGN picks the code:
# surface (the default), color or bb.
#
#   make test                       run every unit testbench of tb/ on the
#                                   surface package, JOBS at a time; exit
#                                   non-zero if one fails
#   make run TB=conv_layer          compile and run one unit testbench (Icarus)
#   make verilate [DESIGN=x]        build the co-simulation testbench of DESIGN
#                                   (Verilator)
#   make lint [DESIGN=x]            elaborate the top of DESIGN (Verilator)
#   make gen                        generate the surface package of EXPORT in GEN
#   make clean
#
# Sources: the file lists common_pkg.f, common.f and $(DESIGN).f (paths
# relative to this directory) name the decoder RTL. This Makefile reads
# common_pkg.f (the shared packages), then the generated package
# $(GEN)/decoder_params_pkg.sv, then common.f (the shared modules, which may
# import it), then $(DESIGN).f (the code's package first), then the generated
# cores $(GEN)/cores/*/*.v.
#
# GEN is the generated directory, by default $(BUILD)/gen/$(DESIGN),
# where python -m cascade.fpga.gen writes. For surface, every target first
# reruns the generator on the recorded export if the package is older than the
# generator. A missing package comes from EXPORT, by default
# $(BUILD)/random_surface.npz: a missing EXPORT is the random export of a
# d = 11 decoder (python -m cascade.export random). PYTHON runs the cascade
# package, by default through uv with the fpga extra; GEN_ARGS passes more
# options to the generator. A color or BB directory older than its generator stops the
# build.
#
# The co-simulation testbenches are tb/tb_decoder_cosim.sv (surface),
# color/tb/tb_color_cosim.sv and bb/tb/tb_bb_cosim.sv. Each includes
# tb/latency_probe.svh, the one definition of the decision latency, and
# tb/link_delay.svh, the link between the parts of a two-FPGA run. The surface
# and color testbenches share the FP32 tail probes of tb/tail_probes.svh.
# SPLIT=<cut> builds a two-FPGA testbench: part b starts at that layer
# (surface, color) or stream (BB). SPLIT defaults to the split of
# $(GEN)/manifest.json; SPLIT= (empty) builds one FPGA. The link delay is a
# run-time plusarg (+link=N), so one build serves every link. BB takes ROUND,
# the fewest cycles between frame starts (default 144).
#
# The unit testbenches use `shortreal`, which Verilator does not support, so
# they run on Icarus; tb_decoder_top (VL_TESTS) runs on Verilator. make reuses
# a Verilator build until a source changes. Output goes to $(SIMDIR),
# which defaults to $(BUILD)/sim_$(DESIGN). BUILD is $(CASCADE_BUILD)/fpga,
# with CASCADE_BUILD from the environment or build in the repository. On a
# cluster, set CASCADE_BUILD to node-local disk: Verilator writes thousands of
# small files.
#
# tb_gru_cell reads reference vectors from $(GEN)/gru_vectors (x.mem, h.mem):
# the GRU input and state of the NumPy integer reference, which
# python -m cascade.fpga.cosim.gru_vectors writes.
#
# JOBS defaults to the CPUs of the SLURM allocation (SLURM_CPUS_PER_TASK), or
# of the machine. Verilator uses the same count: on a shared cluster node,
# -j 0 would start one compile per CPU of the whole node.
DESIGN    ?= surface
IVERILOG  ?= iverilog
VVP       ?= vvp
VERILATOR ?= verilator
PYTHON    ?= uv run --extra fpga python
IVFLAGS   ?= -g2012 -Wall -Wno-timescale
VVP_ARGS  ?=
GEN_ARGS  ?=
EXPORT    ?= $(BUILD)/random_surface.npz
JOBS      ?= $(or $(SLURM_CPUS_PER_TASK),$(shell getconf _NPROCESSORS_ONLN))
CASCADE_BUILD ?= $(abspath ../../../../build)
BUILD     := $(CASCADE_BUILD)/fpga
SIMDIR    ?= $(BUILD)/sim_$(DESIGN)
ROUND     ?= 144

ifeq ($(DESIGN),surface)
GEN       ?= $(BUILD)/gen/surface
TOP       := decoder_top
COSIM_TB  := tb/tb_decoder_cosim.sv
VLFLAGS_DESIGN := -Isurface
else ifeq ($(DESIGN),color)
GEN       ?= $(BUILD)/gen/color
TOP       := color_top
COSIM_TB  := color/tb/tb_color_cosim.sv
GENERATOR := ../gen/color.py
VLFLAGS_DESIGN := -Wno-MULTIDRIVEN -Wno-TIMESCALEMOD
else ifeq ($(DESIGN),bb)
GEN       ?= $(BUILD)/gen/bb
TOP       := bb_top
COSIM_TB  := bb/tb/tb_bb_cosim.sv
GENERATOR := ../gen/bb.py
VLFLAGS_DESIGN := -Wno-MULTIDRIVEN -Wno-TIMESCALEMOD --x-assign unique --x-initial unique -DROUND=$(ROUND)
else
$(error DESIGN must be surface, color or bb, found $(DESIGN))
endif
VLFLAGS ?= --binary --timing -j $(JOBS) -O3 -Wno-fatal -Wno-lint -Wno-style $(VLFLAGS_DESIGN)
COSIM_TOP := $(basename $(notdir $(COSIM_TB)))

# The entries of a file list: one path per line, // comments dropped.
flist = $(shell sed -e 's,//.*,,' $(1))
COMMON_PKG := $(call flist,common_pkg.f)
COMMON_SRC := $(call flist,common.f)
DESIGN_SRC := $(call flist,$(DESIGN).f)
# Recursive (=) so that the wildcard sees the cores after `gen` runs.
RTL = $(COMMON_PKG) $(GEN)/decoder_params_pkg.sv $(COMMON_SRC) $(DESIGN_SRC) $(sort $(wildcard $(GEN)/cores/*/*.v))

# The split of the generated directory (the cosim harness passes SPLIT itself).
SPLIT ?= $(shell $(PYTHON) -c 'import json, sys; print(json.load(open(sys.argv[1])).get("split") or "")' $(GEN)/manifest.json 2>/dev/null)
SPLIT_DEFS = $(if $(SPLIT),-DSPLIT=$(SPLIT))

TESTS := delay_line round_ctrl skip_fifo \
         dsp58_dot3 systolic_skew dw_channel stream_pipe \
         fp32_ops fp32_macc_hw fp32_macc_hw_hold fp32_dot_tree fp32_lut int_to_fp32 \
         temporal_buffer line_buffer window_assemble embedding depthwise_conv monarch conv_layer conv_layer_site \
         linear_readout gru_gate_lane gru_cell frame_mem post_norm
VL_TESTS := decoder_top

.PHONY: all test run verilate lint gen clean surface_only FORCE
# Keep Verilator builds between runs; make would delete them as intermediates.
.PRECIOUS: $(SIMDIR)/verilator/tb_%/Vtb

all: test

# The unit testbenches and `gen` read the surface package.
surface_only:
	@if [ "$(DESIGN)" != surface ]; then echo "this target needs DESIGN=surface"; exit 1; fi

ifeq ($(DESIGN),surface)
# --rerun repeats the recorded export, so a generator change keeps the model's
# parameters.
$(GEN)/manifest.json: $(filter-out ../gen/bb%.py,$(wildcard ../gen/*.py))
	@if [ -f $@ ]; then \
	  $(PYTHON) -m cascade.fpga.gen surface --gen-dir $(abspath $(GEN)) --rerun $(GEN_ARGS); \
	else $(MAKE) --no-print-directory gen; fi
GEN_CHECK := true
else
GEN_CHECK := if [ $(GEN)/manifest.json -ot $(GENERATOR) ]; then \
  echo "$(GEN) is older than $(GENERATOR); rerun the generator"; exit 1; fi
endif

gen: surface_only $(EXPORT)
	$(PYTHON) -m cascade.fpga.gen surface --gen-dir $(abspath $(GEN)) --export $(abspath $(EXPORT)) $(GEN_ARGS)

$(EXPORT):
	@mkdir -p $(@D)
	$(PYTHON) -m cascade.export random surface $@ --d 11 --seed 1

$(SIMDIR):
	@mkdir -p $(SIMDIR)

run: surface_only $(GEN)/manifest.json | $(SIMDIR)
	@if $(IVERILOG) $(IVFLAGS) -o $(SIMDIR)/tb_$(TB).vvp -s tb_$(TB) \
	      $(RTL) tb/tb_$(TB).sv 2> $(SIMDIR)/tb_$(TB).clog; then \
	  $(VVP) $(SIMDIR)/tb_$(TB).vvp $(VVP_ARGS); \
	else echo "COMPILE FAIL: $(TB)"; cat $(SIMDIR)/tb_$(TB).clog; exit 1; fi

lint: $(GEN)/manifest.json
	@$(GEN_CHECK)
	@$(VERILATOR) --lint-only -Wall -Wno-fatal -Wno-TIMESCALEMOD -Wno-DECLFILENAME $(VLFLAGS_DESIGN) \
	  --top-module $(TOP) $(RTL) 2>&1

# Each testbench writes PASS or FAIL to $(SIMDIR)/tb_<name>.result. The recipe never
# fails, so one failing testbench does not stop the others.
$(SIMDIR)/tb_%.result: FORCE | $(SIMDIR)
	@if ! $(IVERILOG) $(IVFLAGS) -o $(SIMDIR)/tb_$*.vvp -s tb_$* \
	        $(RTL) tb/tb_$*.sv > $(SIMDIR)/tb_$*.clog 2>&1; then \
	  echo "  COMPILE FAIL: $*" | tee $@; sed 's/^/      /' $(SIMDIR)/tb_$*.clog; \
	elif $(VVP) $(SIMDIR)/tb_$*.vvp > $(SIMDIR)/tb_$*.log 2>&1 && \
	     grep -q PASS $(SIMDIR)/tb_$*.log; then \
	  echo "  PASS: $*" | tee $@; \
	else echo "  FAIL: $*" | tee $@; sed 's/^/      /' $(SIMDIR)/tb_$*.log; fi

# tb_fp32_macc_hw again on the behavioural model (FP_IP_HOLD): it must give
# the default model's word on the same cycle for every valid input.
$(SIMDIR)/tb_fp32_macc_hw_hold.result: FORCE | $(SIMDIR)
	@if ! $(IVERILOG) $(IVFLAGS) -DFP_IP_HOLD -o $(SIMDIR)/tb_fp32_macc_hw_hold.vvp -s tb_fp32_macc_hw \
	        common/fp32_pkg.sv common/fp32_macc_hw.sv tb/tb_fp32_macc_hw.sv > $(SIMDIR)/tb_fp32_macc_hw_hold.clog 2>&1; then \
	  echo "  COMPILE FAIL: fp32_macc_hw_hold" | tee $@; sed 's/^/      /' $(SIMDIR)/tb_fp32_macc_hw_hold.clog; \
	elif $(VVP) $(SIMDIR)/tb_fp32_macc_hw_hold.vvp > $(SIMDIR)/tb_fp32_macc_hw_hold.log 2>&1 && \
	     grep -q PASS $(SIMDIR)/tb_fp32_macc_hw_hold.log; then \
	  echo "  PASS: fp32_macc_hw_hold" | tee $@; \
	else echo "  FAIL: fp32_macc_hw_hold" | tee $@; sed 's/^/      /' $(SIMDIR)/tb_fp32_macc_hw_hold.log; fi

# tb_gru_cell reads the reference vectors of the generated parameters.
$(GEN)/gru_vectors/h.mem: $(GEN)/manifest.json
	$(PYTHON) -m cascade.fpga.cosim.gru_vectors $(abspath $(GEN))

$(SIMDIR)/tb_gru_cell.result: $(GEN)/gru_vectors/h.mem FORCE | $(SIMDIR)
	@if ! $(IVERILOG) $(IVFLAGS) -o $(SIMDIR)/tb_gru_cell.vvp -s tb_gru_cell \
	        $(RTL) tb/tb_gru_cell.sv > $(SIMDIR)/tb_gru_cell.clog 2>&1; then \
	  echo "  COMPILE FAIL: gru_cell" | tee $@; sed 's/^/      /' $(SIMDIR)/tb_gru_cell.clog; \
	elif $(VVP) $(SIMDIR)/tb_gru_cell.vvp +vectors=$(GEN)/gru_vectors > $(SIMDIR)/tb_gru_cell.log 2>&1 && \
	     grep -q PASS $(SIMDIR)/tb_gru_cell.log; then \
	  echo "  PASS: gru_cell" | tee $@; \
	else echo "  FAIL: gru_cell" | tee $@; sed 's/^/      /' $(SIMDIR)/tb_gru_cell.log; fi

# Build the Verilator testbench tb_<name> into $(SIMDIR)/verilator/tb_<name>/Vtb:
# the co-simulation testbench of DESIGN (with SPLIT), or a unit testbench of tb/ (VL_TESTS).
IS_COSIM = $(filter $(COSIM_TOP),tb_$*)
$(SIMDIR)/verilator/tb_%/Vtb: $(GEN)/manifest.json common_pkg.f common.f $(DESIGN).f $(COMMON_PKG) $(COMMON_SRC) $(DESIGN_SRC) \
                              $(wildcard tb/*.sv tb/*.svh) $(COSIM_TB) | $(SIMDIR)
	@$(GEN_CHECK)
	@mkdir -p $(@D)
	@$(VERILATOR) $(VLFLAGS) $(if $(IS_COSIM),$(SPLIT_DEFS)) -Itb --top-module tb_$* --Mdir $(@D) -o Vtb \
	  $(RTL) $(if $(IS_COSIM),$(COSIM_TB),tb/tb_$*.sv) > $(@D)/build.log 2>&1 \
	  || { tail -60 $(@D)/build.log; exit 1; }

$(SIMDIR)/vl_%.result: $(SIMDIR)/verilator/tb_%/Vtb FORCE
	@if $< > $(SIMDIR)/vl_$*.log 2>&1 && grep -q PASS $(SIMDIR)/vl_$*.log; then \
	  echo "  PASS: $* (Verilator)" | tee $@; \
	else echo "  FAIL: $* (Verilator)" | tee $@; sed 's/^/      /' $(SIMDIR)/vl_$*.log; fi

RESULTS = $(TESTS:%=$(SIMDIR)/tb_%.result) $(VL_TESTS:%=$(SIMDIR)/vl_%.result)

test: surface_only $(GEN)/manifest.json | $(SIMDIR)
	@rm -f $(RESULTS)
	@$(MAKE) --no-print-directory -j$(JOBS) $(RESULTS)
	@echo "-----------------------------------------"
	@if [ "$$(cat $(RESULTS) 2>/dev/null | grep -c PASS)" -ne $(words $(RESULTS)) ]; then \
	  echo "  SUITE: FAIL"; exit 1; \
	else echo "  SUITE: PASS ($(words $(RESULTS)) testbenches)"; fi

verilate: $(SIMDIR)/verilator/$(COSIM_TOP)/Vtb

clean:
	@rm -rf $(SIMDIR)
