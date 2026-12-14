import glob, re, os, numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar, brentq
Om,Ob,h=0.3085,0.0489,0.6766; fb=Ob/Om; fc=1-fb
G=4.30091e-3  # pc (km/s)^2 / Msun
PCKMS_YR=977.79e6  # 1 pc/(km/s) in yr
def tgyr(z):
    f=lambda zz: 1/((1+zz)*np.sqrt(Om*(1+zz)**3+(1-Om)))
    return quad(f,z,np.inf)[0]*977.8/(100*h)*1e9  # yr
def rhobar(z): return Om*2.775366e11*h**2*(1+z)**3/1e18   # Msun/pc^3 proper
EDGES=10**np.arange(-2.5,3.6+1e-9,1/12)
def load(base):
    m=open(base+".meta").read().split("\n")
    kv=dict(x.split("=") for x in m[0].split()); 
    d=dict(z=float(kv["z"]),nHmax=float(kv["nHmax"]),dx=float(kv["dxmin_pc"]),np_total=int(kv["np_total"]))
    d["cen"]=np.array([float(x) for x in m[1].split()[0].split("=")[1].split(",")])
    d["N1000"]=int(m[1].split("N=")[1]); d["R1000"]=float(m[1].split("R1000=")[1].split()[0])
    for l in m:
        if l.startswith("dmcen10000"):
            d["cen10k"]=np.array([float(x) for x in l.split()[0].split("=")[1].split(",")])
    for nm in ("px","py","pz","pm","gx","gy","gz","gdx","gm"):
        d[nm]=np.fromfile(base+"."+nm+".f32",dtype=np.float32).astype(np.float64)
    return d
def radii(d,c,kind):
    if kind=="p": return np.sqrt((d["px"]-c[0])**2+(d["py"]-c[1])**2+(d["pz"]-c[2])**2)
    return np.sqrt((d["gx"]-c[0])**2+(d["gy"]-c[1])**2+(d["gz"]-c[2])**2)
def profile(d,c):
    """returns dict of per-bin arrays: DM grav mass/shell, N, gas shell mass, enclosed masses at r_hi; r in pc"""
    rp=radii(d,c,"p"); rg=radii(d,c,"g")
    nb=len(EDGES)-1
    bp=np.searchsorted(EDGES,rp)-1; bg=np.searchsorted(EDGES,rg)-1
    ok=(bp>=0)&(bp<nb); N=np.bincount(bp[ok],minlength=nb)[:nb]; Md=np.bincount(bp[ok],weights=d["pm"][ok],minlength=nb)[:nb]
    ok=(bg>=0)&(bg<nb); Mg=np.bincount(bg[ok],weights=d["gm"][ok],minlength=nb)[:nb]; ncell=np.bincount(bg[ok],minlength=nb)[:nb]
    dxm=np.bincount(bg[ok],weights=d["gdx"][ok],minlength=nb)[:nb]/np.maximum(ncell,1)
    # enclosed (at edges hi)
    op=np.argsort(rp); cm=np.cumsum(d["pm"][op]); rs=rp[op]
    og=np.argsort(rg); cg=np.cumsum(d["gm"][og]); rgs=rg[og]
    def enc(cs,r,x):
        k=np.searchsorted(r,x,side="right"); return np.where(k>0,cs[np.maximum(k-1,0)],0.0)
    hi=EDGES[1:]; lo=EDGES[:-1]
    V=4*np.pi/3*(hi**3-lo**3)
    return dict(rl=lo,rh=hi,rm=np.sqrt(lo*hi),N=N,Md=Md,Mg=Mg,V=V,rho_d=Md/V,rho_g=Mg/V,dxm=dxm,ncell=ncell,
                Menc_d=enc(cm,rs,hi),Menc_g=enc(cg,rgs,hi),Nenc=enc(np.arange(1,len(rs)+1,dtype=float),rs,hi),rp=rp)
def mle_slope(r,lo,hi):
    """MLE alpha for rho~r^-alpha from radii r in [lo,hi] (pdf ~ r^(2-alpha))"""
    x=r[(r>=lo)&(r<=hi)]; n=len(x)
    if n<20: return np.nan,np.nan,n
    s=np.log(x).sum()
    def nll(a):
        b=3-a; 
        Z=(hi**b-lo**b)/b if abs(b)>1e-9 else np.log(hi/lo)
        return -(( (2-a)*s) - n*np.log(Z))
    o=minimize_scalar(nll,bounds=(-1,6),method="bounded"); a=o.x
    e=1e-3; f2=(nll(a+e)-2*nll(a)+nll(a-e))/e**2
    return a,1/np.sqrt(f2),n
def relax_radius(prof,tref_yr,kappa=1.0):
    """Power+03: t_relax(r)=N/(8 lnN) * r/Vc ; first r (from outside in, smallest r) where t_relax>=kappa*tref. Uses N(<r) DM and M(<r)=DM+gas."""
    r=prof["rh"]; N=prof["Nenc"]; M=prof["Menc_d"]+prof["Menc_g"]
    ok=N>10; Vc=np.sqrt(G*M[ok]/r[ok]); trel=N[ok]/(8*np.log(N[ok]))*r[ok]/Vc*PCKMS_YR
    return r[ok],trel
def conv_r(r,trel,tref,kappa):
    f=trel/(kappa*tref)
    # smallest r such that for all r' >= r f>=1 (outermost crossing)
    bad=np.where(f<1)[0]
    if len(bad)==0: return r[0]
    k=bad.max()
    return r[min(k+1,len(r)-1)] if k<len(r)-1 else np.nan
