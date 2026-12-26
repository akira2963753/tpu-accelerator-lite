/******************************************************************************
* Copyright (C) 2026 Marco
*
* File Name:    IO_REG.sv
* Project:      tpu-accelerator-lite
* Module:       IO_REG
* Author:       Marco <harry2963753@gmail.com>
*
******************************************************************************/
`include "define.vh"

module IO_REG (
    input clk,
    input rst_n,
    input pad_valid,
    input [`HOST_TYPE_W-1:0] pad_type,
    input [`HOST_DATA_W-1:0] pad_data_i,
    input pad_out_ready,
    input core_ready,
    input core_out_valid,
    input [`HOST_DATA_W-1:0] core_data_o,
    input core_busy,
    input core_done,

    output logic core_rst_n,
    output logic pad_ready,
    output logic pad_out_valid,
    output logic [`HOST_DATA_W-1:0] pad_data_o,
    output logic pad_busy,
    output logic pad_done,
    output logic core_valid,
    output logic [`HOST_TYPE_W-1:0] core_type,
    output logic [`HOST_DATA_W-1:0] core_data_i,
    output logic core_out_ready
);

    localparam int BEAT_W = `HOST_TYPE_W + `HOST_DATA_W;

    logic [1:0] rst_sync;
    logic valid_q, ready_q;
    logic [BEAT_W-1:0] beat_q;
    logic [BEAT_W-1:0] fifo [0:3];
    logic [1:0] wr_ptr, rd_ptr;
    logic [2:0] cnt, next_cnt;
    logic push, pop;

    //=============================================================
    //                     Reset Synchronizer
    //=============================================================
    // Asserts at once, releases 2 cycles later on a clock edge
    assign core_rst_n = rst_sync[1];

    always_ff @(posedge clk or negedge rst_n) begin
        if(!rst_n) rst_sync <= '0;
        else rst_sync <= {rst_sync[0], 1'b1};
    end

    //=============================================================
    //                         Host Input
    //=============================================================
    // ready_q is the ready the host saw when it sent beat_q
    assign push = valid_q && ready_q;
    assign pop = core_valid && core_ready;
    assign next_cnt = cnt + push - pop;
    assign core_valid = (cnt != 3'd0);
    assign {core_type, core_data_i} = fifo[rd_ptr];

    always_ff @(posedge clk or negedge core_rst_n) begin
        if(!core_rst_n) begin
            valid_q <= 1'b0;
            ready_q <= 1'b0;
            beat_q <= '0;
            pad_ready <= 1'b0; // no grant until the core has left reset
            wr_ptr <= '0;
            rd_ptr <= '0;
            cnt <= '0;
            for(int i = 0; i < 4; i++) fifo[i] <= '0;
        end
        else begin
            valid_q <= pad_valid;
            ready_q <= pad_ready;
            beat_q <= {pad_type, pad_data_i};
            // Keep room for the beat in flight and the one granted now
            pad_ready <= (next_cnt + pad_ready < 3'd4);
            cnt <= next_cnt;
            if(push) fifo[wr_ptr] <= beat_q;
            if(push) wr_ptr <= wr_ptr + 2'd1;
            if(pop) rd_ptr <= rd_ptr + 2'd1;
        end
    end

    //=============================================================
    //                         Host Output
    //=============================================================
    // Each pad_out_ready cycle grants one beat 2 cycles later
    always_ff @(posedge clk or negedge core_rst_n) begin
        if(!core_rst_n) begin
            core_out_ready <= 1'b0;
            pad_out_valid <= 1'b0;
            pad_data_o <= '0;
            pad_busy <= 1'b0;
            pad_done <= 1'b0;
        end
        else begin
            core_out_ready <= pad_out_ready;
            pad_out_valid <= core_out_valid && core_out_ready;
            pad_data_o <= core_data_o;
            pad_busy <= core_busy;
            pad_done <= core_done;
        end
    end

endmodule
