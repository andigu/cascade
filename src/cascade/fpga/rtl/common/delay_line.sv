// delay_line.sv — a DELAY-cycle delay of a packed bus. DELAY = 0 is a
// pass-through. PRESERVE puts DONT_TOUCH, KEEP and SHREG_EXTRACT = "NO" on the
// registers. The registers have no reset.
module delay_line #(
  parameter int WIDTH = 8,
  parameter int DELAY = 1,
  parameter bit PRESERVE = 1'b0
)(
  input  logic               clk,
  input  logic [WIDTH-1:0]   din,
  output logic [WIDTH-1:0]   dout
);
  if (DELAY == 0) begin: g_passthru
    assign dout = din; 
  end else if (PRESERVE) begin: g_preserved
    (* DONT_TOUCH = "TRUE", KEEP = "TRUE", SHREG_EXTRACT = "NO" *)

    logic [WIDTH-1:0] sr [DELAY];
    integer i;
    
    always_ff @(posedge clk) begin
      sr[0] <= din;
      for (i = 1; i < DELAY; i++) sr[i] <= sr[i-1];
    end
    assign dout = sr[DELAY-1];
  end else begin: g_delay
    logic [WIDTH-1: 0] sr [DELAY]; 
    integer i; 
    always_ff @(posedge clk) begin 
      sr[0] <= din; 
      for (i = 1; i < DELAY; i ++)sr[i] <= sr[i-1]; 
    end 
    assign dout = sr[DELAY-1]; 
  end 

endmodule: delay_line
