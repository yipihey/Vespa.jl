import h5py, numpy as np, json, glob, os, sys
A = json.load(open('/zpool/nvme/data/tabel_scratch/deepzoom/p18/ana_b/anaL28b.json'))['snapshots']
RT = 0.020
for f in sorted(glob.glob('snap_*.h5')):
    if f.endswith('.trim.h5'): continue
    s = A[f]; c = np.array(s['centre']); rk = max(RT, 1.2 * s['nearest_coarse_over_R200'] * s['R200m'])
    with h5py.File(f, 'r') as h:
        x = h['xrel'][()]; tr = x.shape[0] == 3 and x.shape[1] != 3
        d = np.linalg.norm((x.T if tr else x) - c, axis=1); keep = np.where(d < rk)[0]
        with h5py.File(f[:-3] + '.trim.h5', 'w') as o:
            for k in h.keys():
                a = h[k][()]
                o[k] = a[:, keep] if (a.ndim == 2 and a.shape[0] == 3 and a.shape[1] != 3) else a[keep]
            for k, v in h.attrs.items(): o.attrs[k] = v
            o.attrs['trim'] = 'particles within %.4f h^-1Mpc (comoving) of the analyze16 centre %s; full snapshot deleted after analysis (P18)' % (rk, c.tolist())
    os.remove(f); print(f, len(keep), round(rk * 1e3, 2), 'kpc/h', flush=True)
