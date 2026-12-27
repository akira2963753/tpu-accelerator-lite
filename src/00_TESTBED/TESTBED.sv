/******************************************************************************
* Copyright (C) 2026 Marco
*
* File Name:    TESTBED.sv
* Project:      tpu-accelerator-lite
* Module:       TESTBED (CHIP)
* Author:       Marco <harry2963753@gmail.com>
*
******************************************************************************/
`include "define.vh"

module TESTBED;

    //=============================================================
    //                   Sim Mode & SDF Annotate
    //=============================================================
    `ifdef GATE
        initial begin
            $display("======================================");
            $display("  [INFO] GATE-LEVEL SIMULATION START  ");
            $display("======================================");
            `ifdef POST
                $sdf_annotate("../04_APRv2/CHIP_pr.sdf", u_dut, , ,"maximum");
            `else
                $sdf_annotate("../02_SYN/Netlist/CHIP_syn.sdf", u_dut, , ,"maximum");
            `endif
        end
    `else
        initial begin
            $display("======================================");
            $display("  [INFO] BEHAVIORAL SIMULATION START  ");
            $display("======================================");
        end
    `endif

    //=============================================================
    //                          FSDB Dump
    //=============================================================
    // Dump waves when needed.
    `ifdef DUMP
        initial begin
            $fsdbDumpfile("TESTBED.fsdb");
            $fsdbDumpvars(0, TESTBED, "+mda");
        end
    `endif

    //=============================================================
    //                      Design & Pattern
    //=============================================================
    logic clk, rst_n;
    logic [`HOST_DATA_W-1:0] host_data_i;
    logic [`HOST_TYPE_W-1:0] host_type;
    logic host_valid, host_ready;
    logic [`HOST_DATA_W-1:0] host_data_o;
    logic host_out_valid, host_out_ready;
    logic busy, done;
    logic chip_clk;
    logic [`HOST_DATA_W-1:0] chip_data_i;
    logic [`HOST_TYPE_W-1:0] chip_type;
    logic chip_valid, chip_out_ready;

    // Same IO timing as STA: the host edge (negedge clk) is 0.642 ns after the clk pin,
    // and host data arrives 0.4 ns after the host edge
    `ifdef POST
        always @(clk) chip_clk <= #0.858 clk;
        always @(*) begin
            chip_data_i <= #0.4 host_data_i;
            chip_type <= #0.4 host_type;
            chip_valid <= #0.4 host_valid;
            chip_out_ready <= #0.4 host_out_ready;
        end
    `else
        assign chip_clk = clk;
        assign chip_data_i = host_data_i;
        assign chip_type = host_type;
        assign chip_valid = host_valid;
        assign chip_out_ready = host_out_ready;
    `endif

    PATTERN u_pattern (
        .clk(clk),
        .rst_n(rst_n),
        .host_data_i(host_data_i),
        .host_type(host_type),
        .host_valid(host_valid),
        .host_ready(host_ready),
        .host_data_o(host_data_o),
        .host_out_valid(host_out_valid),
        .host_out_ready(host_out_ready),
        .busy(busy),
        .done(done)
    );

    CHIP u_dut (
        .clk(chip_clk),
        .rst_n(rst_n),
        .host_data_i(chip_data_i),
        .host_type(chip_type),
        .host_valid(chip_valid),
        .host_ready(host_ready),
        .host_data_o(host_data_o),
        .host_out_valid(host_out_valid),
        .host_out_ready(chip_out_ready),
        .busy(busy),
        .done(done)
    );

endmodule
