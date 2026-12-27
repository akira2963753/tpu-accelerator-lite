# Die outline on GDS 108;250. Layer and purpose are not in the tech file, so create them first.
create_purpose -name CUSTOM -number 250
create_layer -name CUSTOM_CB -number 108
create_shape -shape_type rect -layer CUSTOM_CB:CUSTOM -boundary [get_attribute [current_block] boundary_bbox]
