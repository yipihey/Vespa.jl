#!/usr/bin/env python3
# P15: colour-map + overlay + H.264 encode the Float32 log10(Sigma) frame stream written by render15.jl.
#   render15.jl ... W H - | encode15.py <params.csv> <out.mp4> [--fps 24] [--lo 3.6] [--hi 7.4] [--poster poster.png] [--title "..."]
# Fixed colour limits (log10 Sigma, h Msun kpc^-2 comoving). Overlays: redshift, comoving scale bar, M_200m of the halo, R_200m circle, colour bar, time bar.
import sys, csv, subprocess, argparse, numpy as np
import matplotlib; matplotlib.use("Agg")
from matplotlib import cm, font_manager
from PIL import Image, ImageDraw, ImageFont
ap = argparse.ArgumentParser(); ap.add_argument("params"); ap.add_argument("out"); ap.add_argument("--fps", type=float, default=24); ap.add_argument("--lo", type=float, default=3.6); ap.add_argument("--hi", type=float, default=7.4)
ap.add_argument("--poster", default=""); ap.add_argument("--W", type=int, default=1920); ap.add_argument("--H", type=int, default=1080); ap.add_argument("--crf", type=int, default=20); ap.add_argument("--cmap", default="inferno")
ap.add_argument("--title", default="3-sigma 10^6 Msun minihalo, dark matter: BlockAMR hybrid zoom in a 16384 Mpc/h PANPHASIA universe (14.8 Msun particles)"); ap.add_argument("--maxframes", type=int, default=0)
ap.add_argument("--box_note", default=""); ap.add_argument("--N", type=int, default=0)
ap.add_argument("--poster_z", type=float, default=None)      # P16: poster = the first frame with z <= poster_z (e.g. the 1e6 Msun crossing) instead of the last frame
A = ap.parse_args(); W, H = A.W, A.H
import time, os
N = A.N                                  # number of frames (render15.jl writes the params file row by row as it renders)
while not os.path.exists(A.params): time.sleep(0.5)
pf = open(A.params); header = None; rows = []
def getrow(k):                            # rows are appended by the renderer; wait for row k
    global header
    while len(rows) <= k:
        line = pf.readline()
        if not line.endswith("\n"):
            time.sleep(0.05); pf.seek(pf.tell() - len(line)) if line else None; continue
        if header is None: header = line.strip().split(","); continue
        rows.append(dict(zip(header, line.strip().split(","))))
    return rows[k]
lut = (matplotlib.colormaps[A.cmap](np.linspace(0, 1, 1024))[:, :3] * 255).astype(np.uint8)
fp = font_manager.findfont("DejaVu Sans"); fpb = font_manager.findfont("DejaVu Sans:bold")
F = lambda s, b=False: ImageFont.truetype(fpb if b else fp, s)
f_big, f_med, f_sm = F(44, True), F(28), F(21)
ff = subprocess.Popen(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(A.fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                       "-crf", str(A.crf), "-preset", "slow", "-movflags", "+faststart", A.out], stdin=subprocess.PIPE)
def fmtM(M):
    if not np.isfinite(M): return "halo not yet collapsed"
    e = int(np.floor(np.log10(M))); return "M₂₀₀ₘ = %.2f × 10^%d M☉" % (M / 10 ** e, e)
def draw_overlay(img, r, k):
    d = ImageDraw.Draw(img, "RGBA")
    z = float(r["z"]); a = float(r["a"])
    d.rectangle([0, 0, W, 64], fill=(0, 0, 0, 120)); d.text((24, 10), A.title, font=f_sm, fill=(235, 235, 235, 255))
    d.text((24, 80), "z = %.1f" % z, font=f_big, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    d.text((24, 134), "a = %.4f   t_cosmic ≈ %.0f Myr" % (a, cosmic_myr(a)), font=f_sm, fill=(230, 230, 230, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))
    d.text((24, 168), fmtM(float(r["M200_Msun"])), font=f_med, fill=(255, 225, 120, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    # R_200m circle
    R2 = float(r["R200_hMpc"]); ppc = float(r["ppc"]); cell_hMpc = float(r["width_hMpc"]) / float(r["width_cells"])
    if np.isfinite(R2):
        rp = R2 / cell_hMpc * ppc
        if 8 < rp < H:
            d.ellipse([W / 2 - rp, H / 2 - rp, W / 2 + rp, H / 2 + rp], outline=(120, 255, 200, 200), width=2)
            d.text((W / 2 + rp * 0.72 + 6, H / 2 - rp * 0.72 - 26), "R₂₀₀ₘ", font=f_sm, fill=(120, 255, 200, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))
    dk = float(r["depth_kpc"]); dtxt = "line of sight: whole region (+-%d ckpc/h)" % round(dk) if dk >= 700 else "line of sight: +-%d ckpc/h about the halo" % round(dk)
    d.text((24, H - 128), dtxt, font=f_sm, fill=(230, 230, 230, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))
    # scale bar (comoving)
    sp = float(r["scale_px"]); sk = float(r["scale_kpc"]); x0, y0 = 40, H - 70
    d.rectangle([x0, y0, x0 + sp, y0 + 8], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
    lab = ("%g comoving kpc/h" % sk) if sk < 1000 else ("%g comoving Mpc/h" % (sk / 1000))
    d.text((x0, y0 - 34), lab, font=f_sm, fill=(255, 255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0, 255))
    # colour bar
    cb_x, cb_y, cb_w, cb_h = W - 70, 120, 24, 520
    grad = lut[np.linspace(1023, 0, cb_h).astype(int)][:, None, :].repeat(cb_w, axis=1); img.paste(Image.fromarray(grad), (cb_x, cb_y))
    d.rectangle([cb_x - 1, cb_y - 1, cb_x + cb_w, cb_y + cb_h], outline=(255, 255, 255, 255))
    for v in np.arange(np.ceil(A.lo), A.hi + 1e-9, 1.0):
        yy = cb_y + (1 - (v - A.lo) / (A.hi - A.lo)) * cb_h; d.line([cb_x + cb_w, yy, cb_x + cb_w + 6, yy], fill=(255, 255, 255, 255)); d.text((cb_x + cb_w + 9, yy - 11), "%g" % v, font=f_sm, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))
    d.text((W - 330, cb_y - 38), "log₁₀ Σ  [h M☉ kpc⁻², comoving]", font=f_sm, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))
    # progress bar
    d.rectangle([0, H - 6, W, H], fill=(40, 40, 40, 255)); d.rectangle([0, H - 6, W * (k + 1) / N, H], fill=(255, 140, 40, 255))
def cosmic_myr(a):          # flat LCDM, Om = 0.3099, h = 0.6774 (radiation neglected: < 1 % at z < 200 for the label)
    Om = 0.3099; h = 0.6774; H0 = 100 * h / 977.8 / 1e3   # 1/Myr
    x = (1 - Om) / Om * a ** 3; t = 2 / (3 * H0 * np.sqrt(1 - Om)) * np.arcsinh(np.sqrt(x)); return t
nbytes = W * H * 4; last = None; pz = None
for k in range(N):
    buf = sys.stdin.buffer.read(nbytes)
    if len(buf) < nbytes: sys.exit("short read at frame %d" % k)
    x = np.frombuffer(buf, dtype=np.float32).reshape(H, W)
    t = np.clip((x - A.lo) / (A.hi - A.lo), 0, 1); rgb = lut[(t * 1023).astype(np.int32)]
    rgb[x < 2.0] = 0
    img = Image.fromarray(rgb); draw_overlay(img, getrow(k), k)
    ff.stdin.write(np.asarray(img).tobytes()); last = img
    if A.poster_z is not None and pz is None and float(getrow(k)["z"]) <= A.poster_z: pz = img.copy()
ff.stdin.close(); ff.wait()
if A.poster and last is not None:
    (pz if pz is not None else last).save(A.poster, optimize=True)
