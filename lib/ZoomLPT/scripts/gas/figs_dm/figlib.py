import glob,os,re,numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
F="/zpool/nvme/data/tabel_scratch/deepzoom/gas/deep/n3/chemfix/v16_L29"
RED=F+"/figs_dm/red"; OUT=F+"/figs_dm"
GEV=37.97   # GeV cm^-3 per Msun pc^-3
# colour-blind-safe (Okabe-Ito); consistent per run
COL={"L29p1":"#D55E00","L29q20":"#0072B2","L29q15":"#009E73","L29p0":"#555555"}
LAB={"L29p1":"p1 (DM $\\leq$ lvl 17)","L29q20":"q20 (DM $\\leq$ lvl 20)","L29q15":"q15 (DM $\\leq$ lvl 15)","L29p0":"p0"}
SHORT={"L29p1":"p1","L29q20":"q20","L29q15":"q15","L29p0":"p0"}
SOFT={"L29p1":0.048,"L29q20":0.006,"L29q15":0.19,"L29p0":0.051}   # effective 3-cell top-hat softening [pc]
PAPER=[(0.058,0.086,1.933,0.153),(0.086,0.126,1.770,0.042),(0.126,0.185,1.198,0.065)]
PAPER_COMMON=(0.068,0.185,1.708,0.035)
MP=2.547e-3
def style():
    plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral","DejaVu Serif"],"mathtext.fontset":"stix",
        "font.size":8,"axes.labelsize":8.5,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7,
        "axes.linewidth":0.6,"xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":False,
        "xtick.major.size":3,"ytick.major.size":3,"xtick.minor.size":1.6,"ytick.minor.size":1.6,"xtick.major.width":0.6,"ytick.major.width":0.6,
        "lines.linewidth":1.1,"savefig.dpi":300,"figure.dpi":150,"legend.frameon":False,"pdf.fonttype":42})
def save(fig,name):
    fig.savefig(OUT+"/"+name+".png",dpi=300,bbox_inches="tight",pad_inches=0.03); fig.savefig(OUT+"/"+name+".pdf",bbox_inches="tight",pad_inches=0.03); plt.close(fig)
_c={}
def get(run,tag):
    k=(run,tag)
    if k not in _c: _c[k]=dict(np.load(RED+"/%s__%s.npz"%(run,tag)))
    return _c[k]
def tags(run):
    return sorted([re.search(r"__(.+)\.npz",f).group(1) for f in glob.glob(RED+"/%s__*.npz"%run)],key=lambda t:float(t))
def hist_rho(r,edges,mp=MP):
    n=np.diff(np.searchsorted(r,edges)); V=4*np.pi/3*(edges[1:]**3-edges[:-1]**3)
    return n,n*mp/V
def shell_rho(r,rc,hw=0.125,mp=MP):
    w=10**hw; n=np.searchsorted(r,rc*w)-np.searchsorted(r,rc/w); V=4*np.pi/3*((rc*w)**3-(rc/w)**3)
    return n*mp/V,n
def mle(r,lo,hi):
    """unbinned MLE of alpha for rho~r^-alpha in [lo,hi] from sorted radii; Fisher error. returns alpha,sig,n"""
    i0=np.searchsorted(r,lo); i1=np.searchsorted(r,hi); n=i1-i0
    if n<20: return np.nan,np.nan,n
    x=np.log(np.asarray(r[i0:i1],dtype=np.float64)); return mle_x(x,lo,hi)
def mle_x(x,lo,hi):
    n=len(x); s=x.mean(); ll,lh=np.log(lo),np.log(hi)
    def mean_lnx(a):  # E[ln r] under pdf ~ r^(2-a) on [lo,hi]
        b=3-a
        if abs(b)<1e-8: return 0.5*(ll+lh)
        return ((lh*np.exp(b*lh)-ll*np.exp(b*ll))/(np.exp(b*lh)-np.exp(b*ll)))-1/b
    def var_lnx(a):
        b=3-a; t=np.linspace(0,1,2001); y=ll+(lh-ll)*t; w=np.exp(b*(y-lh)); w/=np.trapz(w,y); m=np.trapz(w*y,y); return np.trapz(w*(y-m)**2,y)
    f=lambda a:mean_lnx(a)-s
    try: a=brentq(f,-3,9)
    except ValueError: return np.nan,np.nan,n
    return a,1/np.sqrt(n*var_lnx(a)),n
def pc_win(r,lo,hi): return mle(r,lo,hi)
