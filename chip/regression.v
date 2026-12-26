// The regression with three memories as a circuit: a trade goes in, a forecast comes out. Plain Verilog, no vendor parts.
// Same arithmetic, bit for bit, as FixedMultiSpeed in engine/fixed.hpp (Z = W = D = 6, T = 2, Q = 8). testbench.cpp checks that.
//
// One step per clock cycle, and one trade at a time, because each trade needs the memories that the last one left:
//   0  time    add the gap to the time left over, count the clock ticks of each memory, look up the decay factor
//   1  fade    six multiplications of 26 by 7 bits, each in two halves
//   2  join    the two halves
//   3  add     whole half-lives are a shift. Then the new trade is added
//   4  ratio   buys - sells without its sign, and buys + sells, at least one trade
//   5  divide  BITS bits of the three answers per cycle, nine bits in all
//   6  weigh   three multiplications
//   7  sum
module regression #(parameter BITS = 2) (
    input  wire        clk, reset, start,       // start: a trade is waiting. It is ignored while busy
    input  wire [31:0] us,                      // microseconds since the last trade
    input  wire        side,                    // 0 buy, 1 sell
    input  wire [31:0] burst_us,                // same side and closer than this: part of the same burst, so it does not count again
    input  wire [39:0] weights,                 // four signed numbers with 6 fraction bits, the constant in the lowest ten bits
    output wire        busy,
    output reg         done,                    // high for one cycle, together with the forecast
    output reg signed [13:0] out                // 8 fraction bits
);
    localparam CYCLES = (9 + BITS - 1) / BITS;  // that the division takes
    localparam FOUND = CYCLES * BITS;           // bits of the answer after them: nine, or a few more when BITS does not divide nine
    reg [2:0] step; reg [3:0] left; reg counts, now; reg [1:0] last;
    assign busy = step != 0;

    genvar k;
    wire signed [21:0] share [0:2];
    generate for (k = 0; k < 3; k = k + 1) begin : memory
        localparam TICK = 16 + 4 * k;           // half-lives of 2^18, 2^22 and 2^26 microseconds, four ticks each
        reg [TICK-1:0] rest; reg [25:0] buys, sells; reg [5:0] halvings; reg [6:0] decay;
        reg [19:0] b_low, b_high, s_low, s_high; reg [32:0] b, s;
        wire [32:0] total = {1'b0, us} + rest, ticks = total >> TICK;

        reg minus; reg [27:0] r; reg [26:0] n; reg [FOUND-1:0] q; reg signed [21:0] product;
        wire signed [27:0] gap = $signed({2'b0, buys}) - $signed({2'b0, sells});
        wire [26:0] both = {1'b0, buys} + {1'b0, sells};

        // Long division, as on paper: does the divisor still fit into what is left? The answer is never above one.
        reg [27:0] rest_of_r, trial; reg [FOUND-1:0] more_q; integer i;
        always @* begin
            rest_of_r = r; more_q = q;
            for (i = 0; i < BITS; i = i + 1) begin
                trial = rest_of_r - {1'b0, n};
                more_q = more_q << 1 | !trial[27];
                rest_of_r = (trial[27] ? rest_of_r : trial) << 1;
            end
        end
        wire [8:0] answer = q >> (FOUND - 9);
        wire signed [9:0] weight = weights[10 * (k + 1) +: 10];
        assign share[k] = minus ? -product : product;

        always @(posedge clk) begin
            case (step)
            0: if (start) begin
                rest <= total[TICK-1:0]; halvings <= |ticks[32:7] ? 6'd32 : {1'b0, ticks[6:2]};
                case (ticks[1:0]) 0: decay <= 64; 1: decay <= 54; 2: decay <= 45; 3: decay <= 38; endcase
            end
            1: begin b_low <= buys[12:0] * decay; b_high <= buys[25:13] * decay; s_low <= sells[12:0] * decay; s_high <= sells[25:13] * decay; end
            2: begin b <= {b_high, 13'b0} + b_low; s <= {s_high, 13'b0} + s_low; end
            3: begin
                buys  <= (halvings[5] ? 0 : b[32:6] >> halvings[4:0]) + ((counts && !now) ? 64 : 0);
                sells <= (halvings[5] ? 0 : s[32:6] >> halvings[4:0]) + ((counts &&  now) ? 64 : 0);
            end
            4: begin minus <= gap[27]; r <= gap[27] ? -gap : gap; n <= both > 64 ? both : 64; q <= 0; end
            5: begin r <= rest_of_r; q <= more_q; end
            6: product <= weight * $signed({1'b0, answer});
            endcase
            if (reset) begin rest <= 0; buys <= 0; sells <= 0; end
        end
    end endgenerate

    wire signed [21:0] sum = ($signed(weights[9:0]) <<< 8) + share[0] + share[1] + share[2];
    always @(posedge clk) begin
        done <= 0;
        case (step)
        0: if (start) begin counts <= {1'b0, side} != last || us >= burst_us; now <= side; last <= {1'b0, side}; left <= CYCLES; step <= 1; end
        5: begin left <= left - 1; if (left == 1) step <= 6; end
        7: begin out <= sum >>> 6; done <= 1; step <= 0; end
        default: step <= step + 1;
        endcase
        if (reset) begin step <= 0; last <= 2; done <= 0; end
    end
endmodule
