import h5py, numpy as np, itertools
M3="/zpool/nvme/data/tabel_scratch/deepzoom/gas/mask/c5b_lag3_cells.h5"
with h5py.File(M3,"r") as f: cells=f["cells"][:]; lvl=int(f.attrs["lvl"])
print("mask cells", cells.shape, "level", lvl)
cells=cells.astype(np.int64)
if cells.shape[0]!=3: cells=cells.T
# finest-tier region ~ mask dilated by 2 level-24 cells (P17_MASK_DIL=2)
lo=cells.min(axis=1)-2; hi=cells.max(axis=1)+2; sh=tuple(hi-lo+1); occ=np.zeros(sh,bool)
occ[tuple((cells-lo[:,None]))]=True
from scipy.ndimage import binary_dilation
occ=binary_dilation(occ,iterations=2)
print("dilated L24 cells", occ.sum(), "bbox", sh)
idx=np.argwhere(occ)+lo
def touched(B,l):
    s=2**(l-lvl)
    if s>=B:   # each L24 cell spans s/B blocks per axis: count blocks covered by union
        r=s//B; base=idx//(1) ; ranges=np.unique(np.floor(idx*s/B).astype(np.int64),axis=0)
        return len(ranges)*r**3
    return len(np.unique(np.floor(idx*s/B).astype(np.int64)//1,axis=0)) if False else len(np.unique((idx*s)//B,axis=0)) if s<=B and B%s==0 else None
def touched2(B,l):
    s=2**(l-lvl); n=0
    # blocks covering the fine cells of each L24 cell: [i*s,(i+1)*s)
    a=(idx*s)//B; b=((idx+1)*s-1)//B
    keys=set()
    for off in itertools.product(*[range(0,int(max(1,(b[:,k]-a[:,k]).max()+1))) for k in range(3)]):
        m=np.all(a+np.array(off)<=b,axis=1)
        keys.update(map(tuple,(a[m]+np.array(off)).tolist()))
    return len(keys)
def nice(n):
    m=n+(-n)%4
    while True:
        k=m
        for p in (2,3,5,7):
            while k%p==0: k//=p
        if k==1: return m
        m+=4
def c(n,d):          # noise cells of a psi/T/delta region recursion down to the base
    return 0 if d==0 else nice(n+64)**3+c(n//2+104,d-1)
def P2(n,d):         # psi2 region: T chain over E = n+48, S-dealiased source (1.5E)^3 x ~3 units, parent psi2
    return 0 if d==0 else c(n+48,d)+3*(1.5*(n+48))**3+P2(n//2+104,d-1)
def units(B,d): return c(B,d)+P2(B,d)+c(B,d)       # chain 1 (psi1+psi2) + chain 2 (psi1)
k=9.8/units(64,4)
print("calibration: %.3e s per noise-cell unit (L26, B=64, d=4)"%k)
print("%-4s %-4s %-6s %-9s %-10s %-9s %-9s"%("lev","B","touch","units/blk","s/block","total h","s/fine-cell*1e6"))
for l,d in ((26,4),(28,6),(29,7),(30,8)):
    for B in (64,128,256,384):
        t=touched2(B,l); u=units(B,d); sb=k*u; print("L%-3d %-4d %-6d %-9.3e %-10.1f %-9.2f %-9.3f"%(l,B,t,u,sb,t*sb/3600, sb/B**3*1e6))
