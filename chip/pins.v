// A circuit with a register behind every pin. The timing report then covers every path of the circuit itself, from its first adder to its last,
// and leaves out what happens outside the chip. The Python script says which circuit: TOP, and how wide its weights and its output are.
module pins (
    input wire clk, reset, start, side, input wire [31:0] us, burst_us, input wire [`WEIGHTS-1:0] weights,
    output reg busy, done, output reg [`OUT-1:0] out
);
    reg r_reset, r_start, r_side; reg [31:0] r_us, r_burst; reg [`WEIGHTS-1:0] r_weights; wire w_busy, w_done; wire [`OUT-1:0] w_out;
    always @(posedge clk) begin
        r_reset <= reset; r_start <= start; r_side <= side; r_us <= us; r_burst <= burst_us; r_weights <= weights;
        busy <= w_busy; done <= w_done; out <= w_out;
    end
    `TOP circuit (.clk(clk), .reset(r_reset), .start(r_start), .us(r_us), .side(r_side), .weights(r_weights), .busy(w_busy), .done(w_done), .out(w_out)
`ifdef BURST
        , .burst_us(r_burst)
`endif
    );
endmodule
