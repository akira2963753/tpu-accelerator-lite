/******************************************************************************
* Copyright (C) 2026 Marco
*
* File Name:    OP.sv
* Project:      tpu-accelerator-lite
* Module:       OP (Output Processing)
* Author:       Marco <harry2963753@gmail.com>
*
******************************************************************************/

module OP (
    input clk,
    input rst_n,
    input signed [`QMULT_W-1:0] quant_mult,
    input [`QSHIFT_W-1:0] quant_shift,
    input [`ACT_MODE_W-1:0] act_mode,
    input [`ARRAY_S*`ACC_W-1:0] acc_i,
    output logic [`A_BW-1:0] data_o
);

    localparam CALC_W = `ACC_W + `QMULT_W;
    localparam HALF_W = `QMULT_W / 2;
    localparam signed [CALC_W-1:0] SAT_MAX = (1 <<< (`A_W-1)) - 1;
    localparam signed [CALC_W-1:0] SAT_MIN = -(1 <<< (`A_W-1));

    logic signed [`ACC_W-1:0] act_q [0:`ARRAY_S-1];
    logic signed [`ACC_W+HALF_W-1:0] prod_hi_q [0:`ARRAY_S-1];
    logic signed [`ACC_W+HALF_W:0] prod_lo_q [0:`ARRAY_S-1];
    logic signed [CALC_W-1:0] prod_q [0:`ARRAY_S-1];
    logic signed [HALF_W-1:0] mult_hi;
    logic signed [HALF_W:0] mult_lo;

    // quant_mult = mult_hi * 2^HALF_W + mult_lo, with mult_lo >= 0
    assign mult_hi = quant_mult[`QMULT_W-1:HALF_W];
    assign mult_lo = {1'b0, quant_mult[HALF_W-1:0]};

    // TSC holds acc_rd_row until all stages settle, so no stall enable is needed.
    always_ff @(posedge clk or negedge rst_n) begin : CALC_PIPE
        if(!rst_n) begin
            for(int c = 0; c < `ARRAY_S; c++) begin
                act_q[c] <= '0;
                prod_hi_q[c] <= '0;
                prod_lo_q[c] <= '0;
                prod_q[c] <= '0;
            end
        end
        else begin
            for(int c = 0; c < `ARRAY_S; c++) begin
                act_q[c] <= (act_mode == `ACT_RELU && acc_i[`ACC_W*(c+1)-1])? '0 : acc_i[`ACC_W*c +: `ACC_W];
                prod_hi_q[c] <= act_q[c] * mult_hi;
                prod_lo_q[c] <= act_q[c] * mult_lo;
                prod_q[c] <= (CALC_W'(prod_hi_q[c]) <<< HALF_W) + prod_lo_q[c];
            end
        end
    end

    always_comb begin : OUTPUT_PROCESS
        for(int c = 0; c < `ARRAY_S; c++) begin
            logic signed [CALC_W-1:0] q_c;
            q_c = prod_q[c] >>> quant_shift;

            if(act_mode == `ACT_RELU) begin
                if(q_c < 0) data_o[`A_W*c +: `A_W] = 0;
                else if(q_c > SAT_MAX) data_o[`A_W*c +: `A_W] = SAT_MAX[`A_W-1:0];
                else data_o[`A_W*c +: `A_W] = q_c[`A_W-1:0];
            end
            else begin
                if(q_c > SAT_MAX) data_o[`A_W*c +: `A_W] = SAT_MAX[`A_W-1:0];
                else if(q_c < SAT_MIN) data_o[`A_W*c +: `A_W] = SAT_MIN[`A_W-1:0];
                else data_o[`A_W*c +: `A_W] = q_c[`A_W-1:0];
            end
        end
    end

endmodule
