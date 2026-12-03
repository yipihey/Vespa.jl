#!/usr/bin/env python3
"""R7 gate helper: compare two prep work dirs.  ics.h5 and ics_tiers.h5: every dataset bit-identical (file bytes differ by HDF5 timestamps).  table.h5: every dataset bit-identical except
far/alm and far/alm_lattice, which come from float atomics of the GPU deposit and must agree per multipole degree l: l = 0 (a constant potential, no force) is ignored, l = 1 rel rms <= 1e-4, l >= 2 <= 1e-6, alm_lattice <= 2e-8 overall;
attributes 'created' and 'checksum' are ignored.   usage: h5cmp_ic.py dirA dirB   (exit 0 = pass)"""
import sys, h5py, numpy as np
A, B = sys.argv[1].rstrip('/') + '/', sys.argv[2].rstrip('/') + '/'; ok = True
def ds(f):
    out = {}
    with h5py.File(f) as h: h.visititems(lambda n, o: out.__setitem__(n, o[()]) if isinstance(o, h5py.Dataset) else None)
    return out
for f in ('ics.h5', 'ics_tiers.h5', 'table.h5'):
    a, b = ds(A + f), ds(B + f)
    if set(a) != set(b): print(f, 'dataset names differ'); ok = False; continue
    for k in sorted(a):
        if f == 'table.h5' and k in ('far/alm', 'far/alm_lattice'): continue
        if not np.array_equal(a[k], b[k]): print(f, k, 'DIFFERENT'); ok = False
    if f == 'table.h5':
        l = np.floor(np.sqrt(np.arange(625))).astype(int)
        x, y = a['far/alm'].astype(float), b['far/alm'].astype(float)
        for ll, tol in ((1, 1e-4), (2, 1e-6)):
            s = (l == ll) if ll == 1 else (l >= 2); r = np.sqrt(((x[:, s] - y[:, s]) ** 2).mean()) / np.sqrt((x[:, s] ** 2).mean())
            print('  table far/alm l%s rel rms diff %.2e (tol %.0e)' % ('=1' if ll == 1 else '>=2', r, tol)); ok &= bool(r <= tol)
        xl, yl = a['far/alm_lattice'].astype(float), b['far/alm_lattice'].astype(float); r = np.sqrt(((xl - yl) ** 2).mean()) / np.sqrt((xl ** 2).mean())     # dominated by the l = 0 lattice monopole (cancels in alm)
        print('  table far/alm_lattice rel rms diff (all l) %.2e (tol 2e-8)' % r); ok &= bool(r <= 2e-8)
print('h5cmp_ic:', 'PASS' if ok else 'FAIL'); sys.exit(0 if ok else 1)
