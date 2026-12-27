# Signal bumps: one 6 um AP wire from each signal pad to its bump.
# Power nets are left out: route_rdl_flip_chip only takes nets with a single pad pin.
create_routing_rule RDL -widths {AP 6}
set_routing_rule -rule RDL $bump_net
set_attribute $bump_net physical_status unrestricted
route_rdl_flip_chip -layers AP -nets $bump_net
set_attribute $bump_net physical_status locked
