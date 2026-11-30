#!/usr/bin/env python3
# chemfix_v4_nclump.py SNAP.h5 [...] -- number of n_H>1e4 clumps (same FoF as chemfix_v3_rho2proj.py), M_gas(n>1e4), M_gas(n>1e5) from chemfix_dump.jl HDF5.  CPU.
import sys, h5py, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
# same clump definition as chemfix_v3_rho2proj.py (FoF of cells n_H>1e4, link d<0.75(dx_i+dx_j)); count all and those with M>1e-3 Msun
for fn in sys.argv[1:]:
    f = h5py.File(fn, "r"); A = dict(f.attrs); L = A["L"]
    gx = np.c_[f["g_x"][:], f["g_y"][:], f["g_z"][:]]; dx = f["g_dx"][:]; rho = f["g_rho"][:]; nH = A["nHm"] * rho
    Mb = A["fb"] * A["Omega_m"] * 2.775366e11 / A["h"] * L**3; m = rho * dx**3 * Mb
    sel = np.where(nH > 1e4)[0]; tr = cKDTree(gx[sel]); pr = tr.query_pairs(1.5 * dx[sel].max(), output_type="ndarray")
    d = np.linalg.norm(gx[sel][pr[:, 0]] - gx[sel][pr[:, 1]], axis=1); pr = pr[d < 0.75 * (dx[sel][pr[:, 0]] + dx[sel][pr[:, 1]])]
    nc, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sel),) * 2), directed=False)
    Mc = np.bincount(lab, weights=m[sel]); 
    print(fn, "clumps total", nc, " M>1e-3:", (Mc > 1e-3).sum(), " M>0.1:", (Mc > 0.1).sum(), " >1:", (Mc > 1).sum(), " M_gas(n>1e4) = %.3g  M(n>1e5) = %.3g" % (m[nH > 1e4].sum(), m[nH > 1e5].sum()), " top5 M:", np.round(np.sort(Mc)[::-1][:5], 2))
