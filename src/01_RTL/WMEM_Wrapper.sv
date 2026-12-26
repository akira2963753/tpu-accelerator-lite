/******************************************************************************
* Copyright (C) 2026 Marco
*
* File Name:    WMEM_Wrapper.sv
* Project:      tpu-accelerator-lite
* Module:       WMEM_Wrapper
* Author:       Marco <harry2963753@gmail.com>
*
******************************************************************************/

module WMEM_Wrapper (
    input clk,
    input rst_n,
    input [`WMEM_ADDR_W-1:0] addr,
    input [`WMEM_DW-1:0] data_i,
    input en,
    input we,
    output logic [`WMEM_DW-1:0] data_o
);

    localparam PAD_W = `WMEM_PW - `WMEM_DW;
    localparam GROUP_BANKS = 8;
    localparam GROUPS = `WMEM_BANKS / GROUP_BANKS;
    localparam GSEL_LSB = $clog2(GROUP_BANKS);

    logic [`WMEM_BSEL_W-1:0] bsel, s1_bsel, s2_bsel, s3_bsel;
    logic [`WMEM_BANKS-1:0] bank_en, bank_we;
    logic [`WMEM_PW-1:0] macro_data_o [0:`WMEM_BANKS-1];
    logic [`WMEM_PW-1:0] group_data_i [0:GROUPS-1];
    logic [`SRAM_ADDR_W-1:0] group_addr [0:GROUPS-1];
    logic [`WMEM_DW-1:0] group_data_o [0:GROUPS-1];

    assign bsel = addr[`WMEM_ADDR_W-1:`SRAM_ADDR_W];

    // Read latency is 4 cycles: group input register, SRAM, group mux, output mux
    always_ff @(posedge clk or negedge rst_n) begin : BANK_CONTROL
        if(!rst_n) begin
            bank_en <= '0;
            bank_we <= '0;
        end
        else begin
            for(int b = 0; b < `WMEM_BANKS; b++) begin
                bank_en[b] <= en && (bsel == b);
                bank_we[b] <= en && we && (bsel == b);
            end
        end
    end

    // Each group has its own registers, so no SRAM pin is driven across the die
    always_ff @(posedge clk) begin : GROUP_PIPE
        for(int g = 0; g < GROUPS; g++) begin
            if(en && (bsel[`WMEM_BSEL_W-1:GSEL_LSB] == g)) begin
                group_data_i[g] <= {{PAD_W{1'b0}}, data_i};
                group_addr[g] <= addr[`SRAM_ADDR_W-1:0];
            end
            group_data_o[g] <= macro_data_o[g*GROUP_BANKS+s2_bsel[GSEL_LSB-1:0]][0 +: `WMEM_DW];
        end
    end

    always_ff @(posedge clk) begin : READ_PIPE
        if(en) s1_bsel <= bsel;
        s2_bsel <= s1_bsel;
        s3_bsel <= s2_bsel;
        data_o <= group_data_o[s3_bsel[`WMEM_BSEL_W-1:GSEL_LSB]];
    end

    generate
        for(genvar b = 0; b < `WMEM_BANKS; b++) begin : BANK_GEN
            for(genvar m = 0; m < `WMEM_WMACROS; m++) begin : WIDTH_GEN
                TS1N16ADFPCLLLVTA512X45M4SWSHOD u_Weight_Memory (
                    .CLK(clk),
                    .CEB(~bank_en[b]),
                    .WEB(~bank_we[b]),
                    .A(group_addr[b/GROUP_BANKS]),
                    .D(group_data_i[b/GROUP_BANKS][`SRAM_W*m +: `SRAM_W]),
                    .Q(macro_data_o[b][`SRAM_W*m +: `SRAM_W]),
                    .BWEB({`SRAM_W{~bank_we[b]}}),
                    .SLP(1'b0),
                    .DSLP(1'b0),
                    .SD(1'b0),
                    .PUDELAY(),
                    .RTSEL(2'b01),
                    .WTSEL(2'b01)
                );
            end
        end
    endgenerate

endmodule
