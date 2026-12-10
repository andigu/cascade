"""Write the LEF and Liberty of a 1R1W ASAP7 fakeram macro (fakeram7_1r1w_<depth>x<width>).

    python make_fakeram.py --depth 400 --width 64 --out DIR

ORFS ships only single-port (1RW) fakerams for ASAP7. The temporal buffer reads one word and
writes another word in every clock, so it needs one read port and one write port. This script
scales the ORFS macro fakeram_256x64 (FakeRAM 2.0, platforms/asap7/{lef,lib/NLDM}) to that
macro with these assumed factors:

  area     = TWO_PORT_AREA x (area of fakeram_256x64 per bit) x bits
  leakage  = TWO_PORT_AREA x (leakage of fakeram_256x64 per bit) x bits
  clock    = 2 ports x (clock energy of fakeram_256x64) x sqrt(depth / 256) x width / 64
  timing   = as fakeram_256x64: clk -> r0_rd_out 218 ps; setup and hold 50 ps; min period 157 ps

The macro has the pin layout of FakeRAM 2.0: M4 pins on the left edge at a 0.288 um pitch,
M4 VDD/VSS straps over the whole width, and obstructions on M1-M4.
"""

from __future__ import annotations

import argparse
import math
import os

# Reference macro fakeram_256x64 of ORFS ASAP7 (lib/NLDM/fakeram_256x64.lib).
REF_BITS = 256 * 64
REF_AREA = 687.971  # um^2
REF_LEAK = 128.900  # uW
REF_CLK_E = 1.345  # pJ per clock edge, rise and fall each
TWO_PORT_AREA = 1.5  # 8T 1R1W bit cell and the second periphery, relative to 1RW
PIN_PITCH = 0.288
PIN_W = 0.024
SNAP_W, SNAP_H = 0.190, 1.400


def snap(v: float, s: float) -> float:
    return math.ceil(v / s - 1e-9) * s


def pins(depth: int, width: int):
    aw = max(1, math.ceil(math.log2(depth)))
    out = [(f"r0_rd_out[{i}]", "OUTPUT") for i in range(width)]
    out += [(f"r0_addr_in[{i}]", "INPUT") for i in range(aw)]
    out += [(f"w0_addr_in[{i}]", "INPUT") for i in range(aw)]
    out += [("w0_we_in", "INPUT"), ("clk", "INPUT")]
    out += [(f"w0_wd_in[{i}]", "INPUT") for i in range(width)]
    return aw, out


def lef(name: str, depth: int, width: int) -> tuple[str, float, float, float]:
    _, plist = pins(depth, width)
    area = TWO_PORT_AREA * REF_AREA / REF_BITS * depth * width
    h = snap((len(plist) + 2) * PIN_PITCH, SNAP_H)
    w = snap(area / h, SNAP_W)
    L = [
        "VERSION 5.7 ;",
        'BUSBITCHARS "[]" ;',
        f"MACRO {name}",
        f"  FOREIGN {name} 0 0 ;",
        "  SYMMETRY X Y R90 ;",
        f"  SIZE {w:.3f} BY {h:.3f} ;",
        "  CLASS BLOCK ;",
    ]
    for i, (p, d) in enumerate(plist):
        y = 0.048 + i * PIN_PITCH
        L += [
            f"  PIN {p}",
            f"    DIRECTION {d} ;",
            "    USE SIGNAL ;",
            "    SHAPE ABUTMENT ;",
            "    PORT",
            "      LAYER M4 ;",
            f"      RECT 0.000 {y:.3f} {PIN_W:.3f} {y + PIN_W:.3f} ;",
            "    END",
            f"  END {p}",
        ]
    for net, use, off in (("VSS", "GROUND", 0.0), ("VDD", "POWER", 0.384)):
        L += [
            f"  PIN {net}",
            "    DIRECTION INOUT ;",
            f"    USE {use} ;",
            "    PORT",
            "      LAYER M4 ;",
        ]
        y = off
        while y + 0.096 <= h:
            L.append(f"      RECT 0.048 {y:.3f} {w - 0.048:.3f} {y + 0.096:.3f} ;")
            y += 0.768
        L += ["    END", f"  END {net}"]
    L.append("  OBS")
    for m in ("M1", "M2", "M3", "M4"):
        L += [f"    LAYER {m} ;", f"    RECT 0 0 {w:.3f} {h:.3f} ;"]
    L += ["  END", f"END {name}", "", "END LIBRARY", ""]
    return "\n".join(L), w, h, area


def constraint(tpl: str, kind: str) -> str:
    return f"""        timing() {{
            related_pin : clk;
            timing_type : {kind}_rising ;
            rise_constraint({tpl}_constraint_template) {{
                index_1 ("0.009, 0.227");
                index_2 ("0.009, 0.227");
                values ("0.050, 0.050", "0.050, 0.050")
            }}
            fall_constraint({tpl}_constraint_template) {{
                index_1 ("0.009, 0.227");
                index_2 ("0.009, 0.227");
                values ("0.050, 0.050", "0.050, 0.050")
            }}
        }}
"""


def sig_power(tpl: str) -> str:
    return f"""        internal_power() {{
            rise_power({tpl}_energy_template_sigslew) {{
                index_1 ("0.009, 0.227");
                values ("0.013, 0.013")
            }}
            fall_power({tpl}_energy_template_sigslew) {{
                index_1 ("0.009, 0.227");
                values ("0.013, 0.013")
            }}
        }}
"""


def liberty(name: str, depth: int, width: int, area: float) -> str:
    aw, _ = pins(depth, width)
    bits = depth * width
    leak = TWO_PORT_AREA * REF_LEAK / REF_BITS * bits
    clk_e = 2 * REF_CLK_E * math.sqrt(depth / 256) * width / 64
    t = name
    inp = lambda: constraint(t, "setup") + constraint(t, "hold") + sig_power(t)
    return f"""library({name}) {{
    technology (cmos);
    delay_model : table_lookup;
    revision : 1.0;
    comment : "1R1W fakeram scaled from ORFS ASAP7 fakeram_256x64 by cascade/fpga/asic/fakeram/make_fakeram.py";
    time_unit : "1ns";
    voltage_unit : "1V";
    current_unit : "1uA";
    leakage_power_unit : "1uW";
    nom_process : 1;
    nom_temperature : 25.000;
    nom_voltage : 0.7;
    capacitive_load_unit (1,pf);
    pulling_resistance_unit : "1kohm";
    operating_conditions(tt_1.0_25.0) {{
        process : 1;
        temperature : 25.000;
        voltage : 0.7;
        tree_type : balanced_tree;
    }}
    default_cell_leakage_power : 0;
    default_fanout_load : 1;
    default_inout_pin_cap : 0.0;
    default_input_pin_cap : 0.0;
    default_output_pin_cap : 0.0;
    default_max_transition : 0.227;
    default_operating_conditions : tt_1.0_25.0;
    default_leakage_power_density : 0.0;
    slew_derate_from_library : 1.000;
    slew_lower_threshold_pct_fall : 20.000;
    slew_upper_threshold_pct_fall : 80.000;
    slew_lower_threshold_pct_rise : 20.000;
    slew_upper_threshold_pct_rise : 80.000;
    input_threshold_pct_fall : 50.000;
    input_threshold_pct_rise : 50.000;
    output_threshold_pct_fall : 50.000;
    output_threshold_pct_rise : 50.000;
    lu_table_template({t}_mem_out_delay_template) {{
        variable_1 : input_net_transition;
        variable_2 : total_output_net_capacitance;
        index_1 ("1000, 1001");
        index_2 ("1000, 1001");
    }}
    lu_table_template({t}_mem_out_slew_template) {{
        variable_1 : total_output_net_capacitance;
        index_1 ("1000, 1001");
    }}
    lu_table_template({t}_constraint_template) {{
        variable_1 : related_pin_transition;
        variable_2 : constrained_pin_transition;
        index_1 ("1000, 1001");
        index_2 ("1000, 1001");
    }}
    power_lut_template({t}_energy_template_clkslew) {{
        variable_1 : input_transition_time;
        index_1 ("1000, 1001");
    }}
    power_lut_template({t}_energy_template_sigslew) {{
        variable_1 : input_transition_time;
        index_1 ("1000, 1001");
    }}
    library_features(report_delay_calculation);
    type ({t}_DATA) {{
        base_type : array ;
        data_type : bit ;
        bit_width : {width};
        bit_from : {width - 1};
        bit_to : 0 ;
        downto : true ;
    }}
    type ({t}_ADDRESS) {{
        base_type : array ;
        data_type : bit ;
        bit_width : {aw};
        bit_from : {aw - 1};
        bit_to : 0 ;
        downto : true ;
    }}
cell({name}) {{
    area : {area:.3f};
    interface_timing : true;
    memory() {{
        type : ram;
        address_width : {aw};
        word_width : {width};
    }}
    pin(clk) {{
        direction : input;
        capacitance : 0.025;
        clock : true;
        min_period : 0.157 ;
        internal_power() {{
            rise_power({t}_energy_template_clkslew) {{
                index_1 ("0.009, 0.227");
                values ("{clk_e:.3f}, {clk_e:.3f}")
            }}
            fall_power({t}_energy_template_clkslew) {{
                index_1 ("0.009, 0.227");
                values ("{clk_e:.3f}, {clk_e:.3f}")
            }}
        }}
    }}
    bus(r0_rd_out) {{
        bus_type : {t}_DATA;
        direction : output;
        max_capacitance : 0.500;
        memory_read() {{
            address : r0_addr_in;
        }}
        timing() {{
            related_pin : "clk" ;
            timing_type : rising_edge;
            timing_sense : non_unate;
            cell_rise({t}_mem_out_delay_template) {{
                index_1 ("0.009, 0.227");
                index_2 ("0.005, 0.500");
                values ("0.218, 0.218", "0.218, 0.218")
            }}
            cell_fall({t}_mem_out_delay_template) {{
                index_1 ("0.009, 0.227");
                index_2 ("0.005, 0.500");
                values ("0.218, 0.218", "0.218, 0.218")
            }}
            rise_transition({t}_mem_out_slew_template) {{
                index_1 ("0.005, 0.500");
                values ("0.009, 0.227")
            }}
            fall_transition({t}_mem_out_slew_template) {{
                index_1 ("0.005, 0.500");
                values ("0.009, 0.227")
            }}
        }}
    }}
    bus(r0_addr_in) {{
        bus_type : {t}_ADDRESS;
        direction : input;
        capacitance : 0.005;
{inp()}    }}
    bus(w0_addr_in) {{
        bus_type : {t}_ADDRESS;
        direction : input;
        capacitance : 0.005;
{inp()}    }}
    pin(w0_we_in) {{
        direction : input;
        capacitance : 0.005;
{inp()}    }}
    bus(w0_wd_in) {{
        bus_type : {t}_DATA;
        memory_write() {{
            address : w0_addr_in;
            clocked_on : "clk";
        }}
        direction : input;
        capacitance : 0.005;
{inp()}    }}
    cell_leakage_power : {leak:.3f};
}}
}}
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=400)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    name = f"fakeram7_1r1w_{a.depth}x{a.width}"
    text, w, h, area = lef(name, a.depth, a.width)
    with open(os.path.join(a.out, name + ".lef"), "w") as f:
        f.write(text)
    with open(os.path.join(a.out, name + ".lib"), "w") as f:
        f.write(liberty(name, a.depth, a.width, w * h))  # the LEF footprint
    print(f"{name}: {w:.3f} x {h:.3f} um = {w * h:.1f} um^2 (scaled bit area {area:.1f})")


if __name__ == "__main__":
    main()
