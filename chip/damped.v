// The damped regression as a circuit (research/neuralflow/damped.py): a trade goes in, a forecast comes out, and nothing is divided.
// Same arithmetic, bit for bit, as FixedDamped in engine/damped.hpp (Z = 9, W = 10, D = 7, T = 4, R = 6, M = 3, Q = 8). testbench.cpp checks that.
//
// One step per clock cycle, and one trade at a time, because each trade needs the memories that the last one left:
//   0  time     add the gap to the time left over, count the clock ticks of each memory, look up the decay factor
//   1  fade     four multiplications: two memories, and the trades that each side has just made
//   2  shift    whole half-lives are a shift
//   3  find     1 + r = mantissa * 2^e: where is the leading one?      At the same time: weights times the faded memories
//   4  count    1 / (1 + r) is one of eight numbers and a shift
//   5  add      to both memories, or take away.                        At the same time: the sum of the weights times this count
//   6  sum      weight * (memory + count) = weight * memory + weight * count, so nothing had to wait for the new memories
module damped (
    input  wire        clk, reset, start,       // start: a trade is waiting. It is ignored while busy
    input  wire [31:0] us,                      // microseconds since the last trade
    input  wire        side,                    // 0 buy, 1 sell
    input  wire [47:0] weights,                 // three signed numbers with 10 fraction bits, the constant in the lowest 16 bits
    output wire        busy,
    output reg         done,                    // high for one cycle, together with the forecast
    output reg signed [15:0] out                // 8 fraction bits
);
    reg [2:0] step; reg now;
    assign busy = step != 0;

    // 2^(-i / 16) with 7 fraction bits
    function [7:0] decay(input [3:0] i);
        case (i)
            0: decay = 128;  1: decay = 123;  2: decay = 117;  3: decay = 112;  4: decay = 108;  5: decay = 103;  6: decay = 99;  7: decay = 95;
            8: decay = 91;   9: decay = 87;  10: decay = 83;  11: decay = 79;  12: decay = 76;  13: decay = 73;  14: decay = 70; 15: decay = 67;
        endcase
    endfunction
    // 1 / (1 + (i + 1/2) / 8) with 9 fraction bits
    function [8:0] inverse(input [2:0] i);
        case (i) 0: inverse = 482; 1: inverse = 431; 2: inverse = 390; 3: inverse = 356; 4: inverse = 328; 5: inverse = 303; 6: inverse = 282; 7: inverse = 264; endcase
    endfunction

    // The trades that each side has just made: 12 whole and 6 fraction bits, half-life 2^19 microseconds
    reg [14:0] rest; reg [5:0] halvings; reg [7:0] fast; reg [17:0] buys, sells; reg [25:0] pb, ps;
    wire [32:0] total = {1'b0, us} + rest, ticks = total >> 15;
    wire [17:0] just = now ? sells : buys;
    wire [12:0] one_more = {1'b0, just[17:6]} + 13'd1;                      // the whole part of 1 + r. The fraction stays as it is
    reg [18:0] x; reg [3:0] e, e_next; reg [12:0] y;
    always @* begin                                                         // in four halvings: is the leading one in the upper part?
        y = one_more; e_next = 0;
        if (|y[12:8]) begin e_next = e_next + 8; y = y >> 8; end
        if (|y[7:4])  begin e_next = e_next + 4; y = y >> 4; end
        if (|y[3:2])  begin e_next = e_next + 2; y = y >> 2; end
        if (y[1])     begin e_next = e_next + 1; end
    end
    wire [18:0] mantissa = x >> e;
    reg [8:0] count; reg signed [16:0] both; reg signed [26:0] extra;

    genvar k;
    wire signed [33:0] share [0:1];
    generate for (k = 0; k < 2; k = k + 1) begin : memory
        localparam TICK = 18 + 4 * k;           // half-lives of 2^22 and 2^26 microseconds, sixteen ticks each
        // At most 1.3 per second gets in, because every trade makes the next one count less. So 256 is more than such a memory can ever hold.
        reg signed [17:0] net; reg [TICK-1:0] left; reg [5:0] gone; reg [7:0] slow; reg signed [26:0] p; reg signed [33:0] product;
        wire [32:0] sum = {1'b0, us} + left, count_of = sum >> TICK;
        wire signed [26:0] half = (p >>> 6) >>> gone[4:0];                       // one bit more than needed, to round to the nearest
        wire signed [26:0] rounded = (half + 1) >>> 1;
        wire signed [15:0] weight = weights[16 * (k + 1) +: 16];
        assign share[k] = product;
        always @(posedge clk) begin
            case (step)
            0: if (start) begin left <= sum[TICK-1:0]; gone <= |count_of[32:9] ? 6'd32 : {1'b0, count_of[8:4]}; slow <= decay(count_of[3:0]); end
            1: p <= net * $signed({1'b0, slow});
            2: net <= gone[5] ? 0 : rounded;
            3: product <= weight * net;
            5: net <= now ? net - $signed({1'b0, count}) : net + $signed({1'b0, count});
            endcase
            if (reset) begin left <= 0; net <= 0; end
        end
    end endgenerate

    wire signed [34:0] f = ($signed(weights[15:0]) <<< 9) + share[0] + share[1] + (now ? -extra : extra);
    always @(posedge clk) begin
        both <= $signed(weights[31:16]) + $signed(weights[47:32]);          // the weights stand still, so this may take its time
        done <= 0; if (step != 0) step <= step + 1;
        case (step)
        0: if (start) begin now <= side; rest <= total[14:0]; halvings <= |ticks[32:9] ? 6'd32 : {1'b0, ticks[8:4]}; fast <= decay(ticks[3:0]); step <= 1; end
        1: begin pb <= buys * fast; ps <= sells * fast; end
        2: begin buys <= halvings[5] ? 0 : pb[25:7] >> halvings[4:0]; sells <= halvings[5] ? 0 : ps[25:7] >> halvings[4:0]; end
        3: begin
            x <= {one_more, just[5:0]}; e <= e_next;
            if (now) sells <= one_more[12] ? 18'h3ffff : {one_more[11:0], just[5:0]}; else buys <= one_more[12] ? 18'h3ffff : {one_more[11:0], just[5:0]};
        end
        4: count <= inverse(mantissa[5:3]) >> e;
        5: extra <= both * $signed({1'b0, count});
        6: begin out <= f >>> 11; done <= 1; step <= 0; end
        endcase
        if (reset) begin step <= 0; done <= 0; buys <= 0; sells <= 0; rest <= 0; end
    end
endmodule
