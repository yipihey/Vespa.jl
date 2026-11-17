# IC-fast: compare two HDF5 files dataset by dataset: bit-identical, or max|a-b|/max|b| and rms(a-b)/rms(b).  usage: python3 h5cmp.py new.h5 ref.h5
import h5py, numpy as np, sys
a = h5py.File(sys.argv[1], 'r'); b = h5py.File(sys.argv[2], 'r'); worst = 0.0; nbit = 0; n = 0
def visit(name, obj):
    global worst, nbit, n
    if not isinstance(obj, h5py.Dataset): return
    if name not in b: print(f"{name}: missing in ref"); return
    x = obj[()]; y = b[name][()]
    if not isinstance(x, np.ndarray) or x.dtype.kind not in 'fiuc':
        same = (np.asarray(x) == np.asarray(y)).all() if np.shape(x) == np.shape(y) else False
        print(f"{name}: {'identical' if same else 'DIFFERENT'} (non-numeric)"); return
    n += 1
    if x.shape != y.shape: print(f"{name}: shape {x.shape} vs {y.shape}"); worst = np.inf; return
    if x.tobytes() == y.tobytes(): nbit += 1; return
    xd = x.astype(np.float64) if x.dtype.kind != 'c' else x.astype(np.complex128); yd = y.astype(xd.dtype)
    d = np.abs(xd - yd); sc = np.abs(yd).max(); rms = np.sqrt(np.mean(np.abs(yd)**2))
    rel = d.max() / sc if sc > 0 else d.max(); rr = np.sqrt(np.mean(d**2)) / rms if rms > 0 else 0.0
    worst = max(worst, rel)
    print(f"{name}: {x.shape} max rel {rel:.3e}  rms rel {rr:.3e}  (max|ref| {sc:.3e})")
a.visititems(visit)
for k, v in a.attrs.items():
    if k in b.attrs and not np.array_equal(np.asarray(v), np.asarray(b.attrs[k])): print(f"attr {k}: {v} vs {b.attrs[k]}")
print(f"== {n} numeric datasets, {nbit} bit-identical, worst max-rel {worst:.3e}")
