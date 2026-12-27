# for simulation: the Verilog models have no power pins
write_verilog -exclude {empty_modules feedthrough_cells physical_only_cells flip_chip_pad_cells pg_objects} CHIP_pr.v

write_verilog -exclude {empty_modules feedthrough_cells flip_chip_pad_cells physical_only_cells} -force_reference {PVDD*} CHIP_pr_lvs.v

write_sdf CHIP_pr.sdf
