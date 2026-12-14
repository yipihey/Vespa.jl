# slicesdm_plot.py <outdir> <tag=h5path>...  -- overview figures from slicesdm_make.py files (consistent ranges across snapshots/runs).
#   per snapshot: <tag>_overview (z-plane, 6 widths), <tag>_planes (z/x/y planes at 1 and 0.1 pc);  with exactly the tags L29p0_final & L29p1_final also compare_final.
import sys, os, h5py, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib import gridspec
out = sys.argv[1]; files = dict(a.split("=", 1) for a in sys.argv[2:])
WIDTHS = [1000, 100, 10, 1, 0.1, 0.01]
# (key, label, cmap, range) ; range may be dict width->(lo,hi) ; plotted quantity is log10 unless 'lin'
LOGRHO = {1000: (-4.0, -0.5), 100: (-1.2, 1.3), 10: (0.5, 3.0), 1: (2.0, 4.8), 0.1: (3.8, 6.0), 0.01: (5.0, 6.0)}
LOGNH = {1000: (-2.5, 0.5), 100: (-1.0, 2.2), 10: (0.5, 4.5), 1: (3.0, 6.7), 0.1: (5.3, 9.0), 0.01: (8.0, 10.5)}
LOGH2 = {1000: (-5.5, -3.5), 100: (-4.2, -2.8), 10: (-3.5, -2.7), 1: (-2.9, -2.5), 0.1: (-2.8, -2.4), 0.01: (-2.6, -1.6)}
ROWS = [("rhoDM", r"$\log\,\rho_{\rm DM}$ [M$_\odot$ pc$^{-3}$]", "magma", LOGRHO, True),
        ("nH", r"$\log\,n_{\rm H}$ [cm$^{-3}$]", "viridis", LOGNH, True),
        ("T", r"$\log\,T$ [K]", "inferno", (1.5, 4.0), False),
        ("xH2", r"$\log\,x_{\rm H_2}$", "cividis", LOGH2, True),
        ("xHD", r"$\log\,x_{\rm HD}$", "plasma", (-10.0, -5.5), False),
        ("vmag", r"$\log\,|v|$ [km s$^{-1}$]", "cubehelix", (-0.5, 1.3), False),
        ("vr", r"$v_r$ [km s$^{-1}$]", "RdBu_r", (-8.0, 8.0), False),
        ("level", "AMR level", "turbo", (6, 27), False)]
LAB = {"rhoDM": "DM density", "nH": r"$n_{\rm H}$", "T": "T", "xH2": r"$x_{\rm H_2}$", "xHD": r"$x_{\rm HD}$", "vmag": "|v|", "vr": r"$v_r$", "level": "AMR level"}
def prep(key, img):
    if key == "level":
        return np.ma.masked_where(img < 0, img)
    if key == "vr":
        return np.ma.masked_invalid(img)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.ma.masked_invalid(np.log10(np.where(img > 0, img, np.nan)))
def cmap_norm(key, cm, rng):
    if key == "level":
        lv = np.arange(rng[0], rng[1] + 2); cmap = ListedColormap(plt.get_cmap("turbo")(np.linspace(0.04, 0.96, len(lv) - 1))); cmap.set_bad("0.8")
        return cmap, BoundaryNorm(lv - 0.5, cmap.N)
    cmap = plt.get_cmap(cm).copy(); cmap.set_bad("0.8"); return cmap, plt.Normalize(*rng)
def rng_of(spec, w): return spec[w] if isinstance(spec, dict) else spec
def nice(l): return next(x for x in [1000, 500, 200, 100, 50, 20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001] if x <= l)
def lenlab(L): return f"{L:g} pc" if L >= 0.1 else f"{L*1000:g} mpc" if L >= 0.001 else f"{L*1e6:g} µpc"
HALO = [pe.withStroke(linewidth=1.6, foreground="k")]
def draw(ax, grp, key, rng, cm, cdm, ij, tag_letter, first_row, w, pl, show_off=False, dxmin=None):
    ih, iv, inn = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (0, 2, 1)}[pl]
    cmap, norm = cmap_norm(key, cm, rng)
    im = ax.imshow(prep(key, grp[key][...]), origin="lower", extent=[-w / 2, w / 2, -w / 2, w / 2], cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-w / 2, w / 2); ax.set_ylim(-w / 2, w / 2)
    ax.plot([0], [0], marker="+", color="w", ms=6, mew=1.0, path_effects=HALO, zorder=5)            # gas peak
    dh, dv = cdm[ih], cdm[iv]
    if abs(dh) < 0.47 * w and abs(dv) < 0.47 * w: ax.plot([dh], [dv], marker="x", color="c", ms=5, mew=1.1, path_effects=HALO, zorder=5)   # DM centre
    elif show_off: ax.text(0.97, 0.97, f"DM centre off panel\n({np.linalg.norm(cdm):.2g} pc)", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color="w", path_effects=HALO)
    if key == "rhoDM" and w <= 0.1: ax.text(0.97, 0.03, "below DM position\nquantum (0.008-0.016 pc)", transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="w", path_effects=HALO)
    if key == "nH" and dxmin and w / dxmin < 40: ax.text(0.97, 0.03, f"{w/dxmin:.0f} finest\ncells across", transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="w", path_effects=HALO)
    Lb = nice(0.25 * w); y0 = -0.43 * w
    ax.plot([-0.43 * w, -0.43 * w + Lb], [y0, y0], "w-", lw=2.2, solid_capstyle="butt", path_effects=HALO)
    ax.text(-0.43 * w + Lb / 2, y0 + 0.02 * w, lenlab(Lb), color="w", fontsize=6, ha="center", va="bottom", path_effects=HALO)
    ax.text(0.03, 0.97, tag_letter, transform=ax.transAxes, fontsize=7, fontweight="bold", color="w", ha="left", va="top", path_effects=HALO)
    return im
def figure(path, cols, F, A, title):
    """cols: list of (width, plane); rows ROWS.  F: open h5."""
    nc = len(cols); hr = []; 
    for r in ROWS: hr += [1, 0.07] if r[4] else [1]
    nr = len(hr); fig = plt.figure(figsize=(2.15 * nc + 1.5, 2.15 * sum(1 for h in hr if h == 1) + 0.35 * sum(1 for h in hr if h != 1) + 1.0))
    gs = gridspec.GridSpec(nr, nc + 1, width_ratios=[1] * nc + [0.07], height_ratios=hr, wspace=0.04, hspace=0.16, left=0.045, right=0.935, top=0.945, bottom=0.015)
    cdm = np.array(A["cdm_pc"]); ri = 0; letters = "abcdefghijkl"
    for rj, (key, lab, cm, rs, percol) in enumerate(ROWS):
        ims = []
        for ci, (w, pl) in enumerate(cols):
            ax = fig.add_subplot(gs[ri, ci]); rng = rng_of(rs, w)
            im = draw(ax, F[f"w{w:g}_{pl}"], key, rng, cm, cdm, None, f"{letters[rj]}{ci+1}", rj == 0, w, pl, show_off=(key == "rhoDM"), dxmin=A["dxmin_pc"])
            if ci == 0: ax.set_ylabel(LAB[key] + ("\n" + lab if percol else ""), fontsize=8)
            if rj == 0: ax.set_title(f"{lenlab(w)} ({pl}-plane)" if len(set(c[1] for c in cols)) > 1 else f"{lenlab(w)}", fontsize=10)
            if percol:
                cax = fig.add_subplot(gs[ri + 1, ci]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=6, pad=1); cb.locator = matplotlib.ticker.MaxNLocator(3); cb.update_ticks()
            ims.append(im)
        if percol: ri += 2
        else:
            cax = fig.add_subplot(gs[ri, nc]); cb = fig.colorbar(ims[0], cax=cax); cb.set_label(lab, fontsize=8); cb.ax.tick_params(labelsize=7)
            if key == "level": cb.set_ticks(np.arange(rs[0], rs[1] + 1, 3)); 
            ri += 1
    fig.suptitle(title, fontsize=9.5, y=0.985)
    fig.savefig(path + ".png", dpi=200); fig.savefig(path + ".pdf"); plt.close(fig)
def title_of(tag, A):
    return (f"{tag}   z = {A['z']:.3f}   peak $n_{{\\rm H}}$ = {A['nHmax']:.2e} cm$^{{-3}}$   finest cell {A['dxmin_pc']:.2g} pc (level {int(A['lpk'])})    slices through the gas peak, proper pc\n"
            r"+ gas density peak,  $\times$ DM centre (shrinking sphere);  DM: slab $w/8$, kNN-kernel (K=48);  $v$ relative to gas within 0.5 pc;  grey = outside extracted region")
if __name__ == "__main__":
    os.makedirs(out, exist_ok=True)
    for tag, fn in files.items():
        F = h5py.File(fn, "r"); A = dict(F.attrs)
        figure(f"{out}/{tag}_overview", [(w, "z") for w in WIDTHS], F, A, title_of(tag, A))
        figure(f"{out}/{tag}_planes", [(w, p) for w in (1, 0.1) for p in "zxy"], F, A, title_of(tag, A) + "\nplanes: z = (x,y), x = (y,z), y = (x,z)")
        print("plotted", tag, flush=True)
    if "L29p0_final" in files and "L29p1_final" in files:
        F0 = h5py.File(files["L29p0_final"], "r"); F1 = h5py.File(files["L29p1_final"], "r")
        rows = [r for r in ROWS if r[0] in ("rhoDM", "nH", "T", "xH2")]; ws = [100, 10, 1, 0.1]
        nc = 2 * len(ws); hr = []
        for r in rows: hr += [1, 0.07] if r[4] else [1]
        fig = plt.figure(figsize=(2.0 * nc + 1.2, 2.05 * len(rows) + 1.2))
        gs = gridspec.GridSpec(len(hr), nc + 1, width_ratios=[1] * nc + [0.07], height_ratios=hr, wspace=0.03, hspace=0.16, left=0.04, right=0.94, top=0.895, bottom=0.015)
        ri = 0
        for rj, (key, lab, cm, rs, percol) in enumerate(rows):
            for wi, w in enumerate(ws):
                for k, (nm, FF) in enumerate((("L29p0", F0), ("L29p1", F1))):
                    ci = 2 * wi + k; ax = fig.add_subplot(gs[ri, ci]); A_ = dict(FF.attrs)
                    im = draw(ax, FF[f"w{w:g}_z"], key, rng_of(rs, w), cm, np.array(A_["cdm_pc"]), None, "", False, w, "z", show_off=(key == "rhoDM"), dxmin=A_["dxmin_pc"])
                    if rj == 0: ax.set_title(f"{nm}\n{lenlab(w)}", fontsize=9)
                    if ci == 0: ax.set_ylabel(LAB[key] + ("\n" + lab if percol else ""), fontsize=8)
                    if percol and k == 0:
                        cax = fig.add_subplot(gs[ri + 1, ci:ci + 2]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=6, pad=1); cb.locator = matplotlib.ticker.MaxNLocator(3); cb.update_ticks()
            if not percol:
                cax = fig.add_subplot(gs[ri, nc]); cb = fig.colorbar(im, cax=cax); cb.set_label(lab, fontsize=8); cb.ax.tick_params(labelsize=7)
            ri += 2 if percol else 1
        A0 = dict(F0.attrs); A1 = dict(F1.attrs)
        fig.suptitle(f"L29p0 (z={A0['z']:.3f}, $n_{{\\rm H,max}}$={A0['nHmax']:.2e}) vs L29p1 (z={A1['z']:.3f}, $n_{{\\rm H,max}}$={A1['nHmax']:.2e}): final snapshots, slices through each gas peak (proper pc)\n"
                     r"+ gas peak,  $\times$ DM centre", fontsize=9.5, y=0.985)
        fig.savefig(f"{out}/compare_final.png", dpi=200); fig.savefig(f"{out}/compare_final.pdf"); plt.close(fig); print("plotted compare")
