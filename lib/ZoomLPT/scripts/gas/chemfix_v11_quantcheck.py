# chemfix_v11_quantcheck.py SNAP.h5 -- check that every block origin in a chemfix_dump.jl HDF5 sits on the Float32(gi0)+gfr quantisation grid (2^-17 top cell for x_top>=64, 2^-18 for 32..64): proves the snapshot positions are rounded.
import h5py, numpy as np, sys
fn=sys.argv[1]; f=h5py.File(fn,"r"); A=dict(f.attrs); c=np.array(A["cpeak"])
X=[f["g_"+a][:] for a in "xyz"]; l=f["g_l"][:]; rho=f["g_rho"][:]
PC=A["L"]*1e6/(A["h"]*(1+A["z"])); w1=lambda d:d-np.round(d)
r=np.sqrt(sum((w1(X[k]-c[k])*PC)**2 for k in range(3)))
print(fn,"nHmax %.3g"%(A["nHm"]*rho.max()), "cpeak*128",c*128)
for L in range(14,23):
    s=(l==L)&(r<0.5*max(1,2**(L-18)) if False else (l==L))
    if s.sum()<100: continue
    out=[]
    for k in range(3):
        idx=np.round(X[k][s]*2.0**(L+7)-0.5).astype(np.int64)
        blk=idx>>3
        # predicted quantum in blocks of 8 cells: topcell quantum 2^-17 (>=64) or 2^-18 (32..64)
        tc=X[k][s]*128; q=np.where(tc>=64,2.0**-17,2.0**-18)
        qcells=np.maximum(1,(q*2.0**L)/8)  # in blocks
        # check blk divisible by qcells for all
        ok=np.mean((blk % qcells.astype(np.int64))==0)
        out.append("%s: frac blocks on quantum grid %.4f (quantum %s blocks)"%("xyz"[k],ok,np.unique(qcells)))
    print(" L",L,s.sum()," | ".join(out))
