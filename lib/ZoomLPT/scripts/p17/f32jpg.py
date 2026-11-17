#!/usr/bin/env python3
# P17: colour-map raw render frames (f%05d.f32, H x W Float32 log10 Sigma) to JPEG with the encode15 LUT (no overlays): f32jpg.py <dir> <W> <H> [lo hi] [crop: x0 y0 w h]
import sys, glob, os, numpy as np, matplotlib
from PIL import Image
d, W, H = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); lo = float(sys.argv[4]) if len(sys.argv) > 4 else 3.7; hi = float(sys.argv[5]) if len(sys.argv) > 5 else 5.9
crop = [int(x) for x in sys.argv[6:10]] if len(sys.argv) > 9 else None
lut = (matplotlib.colormaps["inferno"](np.linspace(0, 1, 1024))[:, :3] * 255).astype(np.uint8)
for f in sorted(glob.glob(os.path.join(d, "f*.f32"))):
    x = np.fromfile(f, dtype=np.float32).reshape(H, W); t = np.clip((x - lo) / (hi - lo), 0, 1); rgb = lut[(t * 1023).astype(np.int32)]
    im = Image.fromarray(rgb)
    if crop: im = im.crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]))
    im.save(f[:-4] + ".jpg", quality=90)
