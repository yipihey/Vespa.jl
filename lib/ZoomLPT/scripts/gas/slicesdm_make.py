# slicesdm_make.py <extract.h5> <out.h5> -- slice images through the gas density peak from a slicesdm_extract.jl reduction.
# Gas: point-sampled AMR leaf cell at each pixel (finest containing level).  DM: slab-averaged adaptive kNN-kernel density (gather SPH):
#   at each pixel and NZ sub-planes inside a slab of thickness width/8, rho = sum_{j<K} m_j W(r_j/H)/H^3, H = distance to the K-th nearest DM particle (K=48),
#   W = cubic spline (support H, normalised); the NZ sub-planes are averaged.  Particle masses m = V*rho_bar_m (gravitating, f_c included).
# Velocities: relative to the mass-weighted bulk velocity of the gas within 0.5 pc of the peak; v_r = v . rhat (peak centre), |v|.  CPU only.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
NPX = int(__import__("os").environ.get("SD_NPX", "512")); K = 48; NZ = 5; NW = int(__import__("os").environ.get("SD_WORKERS", "8"))
WIDTHS = [1000, 100, 10, 1, 0.1, 0.01]
CFG = [(w, "z") for w in WIDTHS] + [(w, p) for w in (1, 0.1) for p in "xy"]
f = h5py.File(sys.argv[1], "r"); A = dict(f.attrs); pcbox = A["pcbox"]; cpk = np.array(A["cpk"])
X = f["X"][...]; Y = f["Y"][...]; Z = f["Z"][...]; dx = f["dx"][...]; lev = f["lev"][...]
rho = f["rho"][...]; T = f["T"][...]; xH2 = f["xH2"][...]; xHD = f["xHD"][...]; V = np.stack([f["vx"][...], f["vy"][...], f["vz"][...]], 1).astype(np.float64)
P = np.stack([f["pxp"][...], f["pyp"][...], f["pzp"][...]], 1); pm = f["pm"][...] * A["fc"]   # gravitating DM mass = V rho_bar_m f_c (2.547e-3 Msun for the tier-0 particles)
print("cells", len(X), "particles", len(P), flush=True)
# DM positions in the snapshot are float32 box coordinates -> quantised to 2^(e-23) pcbox (e = binade of the coordinate): dequantise with a fixed-seed uniform jitter of +-q/2
# (each particle's true position is uniformly distributed in its cell); removes lattice artefacts, cannot restore structure below q.
quant = 2.0 ** (np.floor(np.log2(cpk)) - 23) * pcbox; print("position quantum per axis [pc]", quant, flush=True)
rng = np.random.default_rng(12345)
for ax_ in range(3): P[:, ax_] += (rng.random(len(P)) - 0.5) * quant[ax_]
# ---- gas bulk velocity & DM centre
off = (np.stack([X, Y, Z], 1) - cpk); off -= np.round(off); off *= pcbox
gm = rho.astype(np.float64) * dx ** 3
b = np.linalg.norm(off, axis=1) < 0.5
vb = (gm[b, None] * V[b]).sum(0) / gm[b].sum(); print("bulk v within 0.5 pc [km/s]", vb, "ncell", b.sum())
c = np.zeros(3); R = 50.0; cen = {}
while True:   # shrinking sphere, Power+03 style, as dmcheck_extract.jl
    m = np.einsum("ij,ij->i", P - c, P - c) < R * R
    if m.sum() < 20: break
    c = (pm[m, None] * P[m]).sum(0) / pm[m].sum()
    for t in (10000, 1000):
        if m.sum() <= t and t not in cen: cen[t] = (c.copy(), R, int(m.sum()))
    if m.sum() <= 1000: break
    R *= 0.8
cdm, Rdm, ndm = cen.get(1000, (c, R, 0)); print("DM centre offset from gas peak [pc]", cdm, np.linalg.norm(cdm), "R", Rdm, "N", ndm, flush=True)
# ---- gas lookup tables per level
levels = sorted(set(lev.tolist()), reverse=True); tab = {}
dxl = {l: float(dx[lev == l][0]) for l in levels}
cell_idx = np.stack([np.floor(np.stack([X, Y, Z], 1) / dx[:, None]).astype(np.int64)], 0)[0]
BIAS = 1 << 20
def key(ijk): return ijk[..., 0] + (ijk[..., 1] << 21) + (ijk[..., 2] << 42)
for l in levels:
    s = np.nonzero(lev == l)[0]; ref = np.floor(cpk / dxl[l]).astype(np.int64)
    kk = key(cell_idx[s] - ref + BIAS); o = np.argsort(kk); tab[l] = (ref, kk[o], s[o])
def gas_index(pos_pc):   # pos_pc: (n,3) proper-pc offsets from the peak
    n = len(pos_pc); out = -np.ones(n, np.int64); ab = cpk + pos_pc / pcbox
    for l in levels:
        todo = np.nonzero(out < 0)[0]
        if len(todo) == 0: break
        ref, kk, s = tab[l]; ijk = np.floor(ab[todo] / dxl[l]).astype(np.int64) - ref + BIAS
        ok = np.all((ijk >= 0) & (ijk < 2 * BIAS), 1); todo, ijk = todo[ok], ijk[ok]
        q = key(ijk); j = np.searchsorted(kk, q); j[j >= len(kk)] = len(kk) - 1; hit = kk[j] == q
        out[todo[hit]] = s[j[hit]]
    return out
# ---- DM kernel density
tree = cKDTree(P, leafsize=32, balanced_tree=False, compact_nodes=False); print("tree built", flush=True)
def wcs(q):
    return np.where(q < 0.5, 1 - 6 * q ** 2 + 6 * q ** 3, 2 * (1 - q) ** 3).clip(0) * (q < 1) * 8 / np.pi
def dm_density(pts):
    d, idx = tree.query(pts, k=K, workers=NW); H = d[:, -1:]
    return (pm[idx] * wcs(d / H)).sum(1) / H[:, 0] ** 3, H[:, 0]
# ---- images
axes = {"z": (0, 1, 2), "x": (1, 2, 0), "y": (0, 2, 1)}   # (horizontal, vertical, normal)
out = h5py.File(sys.argv[2], "w")
for k_, v_ in A.items(): out.attrs[k_] = v_
out.attrs["cdm_pc"] = cdm; out.attrs["dm_shrink_R_pc"] = Rdm; out.attrs["dm_shrink_N"] = ndm; out.attrs["vbulk_kms"] = vb; out.attrs["K"] = K; out.attrs["pos_quantum_pc"] = quant; out.attrs["NZ"] = NZ; out.attrs["npx"] = NPX
for w, pl in CFG:
    ih, iv, inn = axes[pl]; u = (np.arange(NPX) + 0.5) / NPX * w - w / 2; U, Vv = np.meshgrid(u, u)
    pos = np.zeros((NPX * NPX, 3)); pos[:, ih] = U.ravel(); pos[:, iv] = Vv.ravel()
    gi = gas_index(pos); ok = gi >= 0; g = f"w{w:g}_{pl}"; grp = out.create_group(g); grp.attrs["width_pc"] = w; grp.attrs["plane"] = pl
    rr = np.linalg.norm(pos, axis=1); rhat = pos / np.maximum(rr, 1e-30)[:, None]
    def put(name, val, fill=np.nan):
        a = np.full(NPX * NPX, fill, np.float32); a[ok] = val; grp[name] = a.reshape(NPX, NPX)
    put("nH", A["nHm"] * rho[gi[ok]]); put("T", T[gi[ok]]); put("xH2", xH2[gi[ok]]); put("xHD", xHD[gi[ok]]); put("level", lev[gi[ok]], fill=-1)
    vv = V[gi[ok]] - vb; put("vmag", np.linalg.norm(vv, axis=1)); put("vr", (vv * rhat[ok]).sum(1))
    t = w / 8; dens = np.zeros(NPX * NPX); Hs = np.zeros(NPX * NPX)
    for zk in range(NZ):
        p2 = pos.copy(); p2[:, inn] = (-t / 2 + (zk + 0.5) / NZ * t); r_, H_ = dm_density(p2); dens += r_ / NZ; Hs += H_ / NZ
    grp["rhoDM"] = dens.reshape(NPX, NPX).astype(np.float32); grp["Hsm"] = Hs.reshape(NPX, NPX).astype(np.float32)
    print(f"{g}: gas covered {ok.mean()*100:.1f}%  levels {lev[gi[ok]].min() if ok.any() else None}..{lev[gi[ok]].max() if ok.any() else None}  rhoDM median {np.median(dens):.3g} Msun/pc3  H median {np.median(Hs):.3g} pc", flush=True)
out.close(); print("done")
