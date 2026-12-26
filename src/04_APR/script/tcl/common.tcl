# shared settings and helpers, sourced first by every step
set LIB CHIP_R4
set P ./script/tcl
set_host_options -max_cores 8

# save the working block, a named copy and the library
proc save_step {name} {
    global LIB
    save_block
    save_block -as $LIB:$name.design
    save_lib
}

# IO pad supply is 1.8 V +/-10%; connect_pg_net clears it, so call this again after it
proc set_pad_voltage {} {
    set_voltage 1.62 -corners max -object_list VDDPST
    set_voltage 1.98 -corners min -object_list VDDPST
}

# floating wires, vias and macro pins should all be 0
proc check_pg_conn {} {
    check_pg_connectivity -nets {VDD VSS} -check_macro_pins all -check_std_cell_pins none
}
