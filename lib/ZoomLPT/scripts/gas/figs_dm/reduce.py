"""Reduce raw conv_dm particle dumps to compact per-snapshot npz (sorted DM radii about 3 centres, gas profile, reliability radii).
usage: reduce.py RUN TAG ...   (TAG like 1e+09). CPU only."""
import glob,sys,os,numpy as np
from dmlib import *
D="/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29/conv_dm/data"
OUT="/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29/figs_dm/red"
os.makedirs(OUT,exist_ok=True)
RMAX=30.0
def rad(base,c,rmax,chunk=60_000_000):
    X=[np.memmap(base+"."+k+".f32",dtype=np.float32,mode="r") for k in ("px","py","pz")]
    out=[]
    for i in range(0,len(X[0]),chunk):
        a=X[0][i:i+chunk].astype(np.float64)-c[0]; b=X[1][i:i+chunk].astype(np.float64)-c[1]; d=X[2][i:i+chunk].astype(np.float64)-c[2]
        r=np.sqrt(a*a+b*b+d*d); out.append(r[r<rmax].astype(np.float32))
    r=np.concatenate(out); r.sort(); return r
for run,tag in zip(sys.argv[1::2],sys.argv[2::2]):
    f=glob.glob(D+"/%s__snap_nH%s_z*.meta"%(run,tag))[0]; base=f[:-5]
    d=load(base); c=d["cen"]; c10=d.get("cen10k",c)
    mp=np.median(d["pm"][:200000]); 
    p=profile(d,c); p.pop("rp")
    near=d["pm"][((d["px"]-c[0])**2+(d["py"]-c[1])**2+(d["pz"]-c[2])**2)<RMAX**2]
    assert near.max()<1.01*near.min(), "mixed masses inside RMAX"
    rd=rad(base,c,RMAX); rg=rad(base,np.zeros(3),3.0); r10=rad(base,c10,3.0)
    z=d["z"]; tage=tgyr(z)
    r_,tr=relax_radius(p,tage); rP06=conv_r(r_,tr,tage,0.6); rP10=conv_r(r_,tr,tage,1.0)
    np.savez(OUT+"/%s__%s.npz"%(run,tag),run=run,tag=tag,z=z,nH=d["nHmax"],dx=d["dx"],mp=mp,off=np.linalg.norm(c),off10k=np.linalg.norm(c10),
        R1000=d["R1000"],cen=c,cen10k=c10,rdm=rd,rgp=rg,r10k=r10,rP06=rP06,rP10=rP10,tage=tage,
        **{k:v for k,v in p.items()})
    print(run,tag,"z=%.4f nH=%.3e N(<30)=%d rN100=%.4f rP06=%.4f rP10=%.4f off=%.4f"%(z,d["nHmax"],len(rd),rd[99],rP06,rP10,np.linalg.norm(c)),flush=True)
print("===== EXIT 0 =====")
