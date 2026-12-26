# Close the 1.4 um poly gap beside three IO corners (PO.A.4, PO.S.25).
# The dummy arrays stop one cell short of the corner, so stretch their pitch a little.
# usage: python3 fix_feol.py out.gds FEOL.gds
import struct, sys

# axis, low, high, old pitch, new pitch, x range, y range (nm)
GROUPS = [
    (1, 1728336, 1739088, 1344, 1440, (0, 27700), (1728336, 1739088)),           # top left
    (0, 1727344, 1739816, 2465, 2615, (1727344, 1739816), (1790016, 1816000)),   # top right
    (0, 1700376, 1739816, 2465, 2505, (1700376, 1739816), (0, 29000)),           # bottom right
]

data = open(sys.argv[2], 'rb').read()
out = bytearray(data)
pos = 0
name = b''
count = 0
while pos < len(data):
    length, tag = struct.unpack('>HH', data[pos:pos+4])
    if length < 4:
        break
    body = data[pos+4:pos+length]
    if tag == 0x0800:       # BOUNDARY
        name = b''
    if tag == 0x1206:       # SNAME
        name = body
    if tag == 0x1003 and b'CELL3WIIMP' in name:
        xy = list(struct.unpack('>%di' % (len(body)//4), body))
        for axis, low, high, old, new, xr, yr in GROUPS:
            if all(xr[0] <= v <= xr[1] for v in xy[::2]) and all(yr[0] <= v <= yr[1] for v in xy[1::2]):
                xy[axis::2] = [low+(v-low)*new//old for v in xy[axis::2]]
                out[pos+4:pos+length] = struct.pack('>%di' % len(xy), *xy)
                count += 1
                break
    pos += length
open(sys.argv[1], 'wb').write(out)
print(count, 'arrays changed')
