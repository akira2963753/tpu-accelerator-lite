# usage: python3 merge_fill.py out.gds chip.gds FEOL.gds BEOL.gds
# "layout filemerge -createtop" also places every unused library cell at (0,0), so add only the
# two fill cells to CHIP. All files must have the same units and no cell name in common.
import sys
def split(f):
    d = open(f, "rb").read()
    a = d.find(b"\x00\x1c\x05\x02")
    return d[:a], d[a:d.rfind(b"\0\4\4\0")]
def sref(n):
    n += b"\0"*(len(n)%2)
    r = b"\0\4\x0a\0\0" + bytes([len(n)+4])
    r += b"\x12\6" + n + b"\0\x0c\x10\3"
    return r + bytes(8) + b"\0\4\x11\0"
out, chip, feol, beol = sys.argv[1:]
h, c = split(chip)
t = b"\0\x08\6\6CHIP"
assert c.count(t) == 1
k = c.find(t) + 8
s = sref(b"F16aCHIP") + sref(b"B10aCHIP")
o = open(out, "wb")
o.write(h + c[:k] + s)
o.write(c[k:])
o.write(split(feol)[1])
o.write(split(beol)[1])
o.write(b"\0\4\4\0")
o.close()
