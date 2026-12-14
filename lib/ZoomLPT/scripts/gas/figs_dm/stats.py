from figlib import *
import glob
out=open(OUT+"/robustness_numbers.txt","w")
def P(*a):
    t=" ".join(str(x) for x in a); print(t); out.write(t+"\n")
WIN=[(w[0],w[1]) for w in PAPER]+[PAPER_COMMON[:2]]
P("== centring: MLE alpha in paper windows (0.058-0.086, 0.086-0.126, 0.126-0.185, common 0.068-0.185), DM centre (shrinking sphere N<=1000) | N<=1e4 sphere | gas density peak")
for tag in ("1e+09","1e+10"):
    for r in ("L29p1","L29q20","L29q15"):
        d=get(r,tag); row=[]
        for key in ("rdm","r10k","rgp"):
            row.append(" ".join("%.2f+-%.2f"%mle(d[key],lo,hi)[:2] for lo,hi in WIN))
        P(r,tag,"nH=%.2e offset(DM-gas peak)=%.4f pc |"%(d["nH"],d["off"])," | ".join(row))
P("\n== particle noise: random halves of the DM particles in the window range (r<0.2 pc), alpha(half A) vs alpha(half B)")
rng=np.random.default_rng(1)
for tag in ("1e+09","1e+10"):
    for r in ("L29p1","L29q20","L29q15"):
        d=get(r,tag); x=d["rdm"][d["rdm"]<0.2].astype(np.float64); m=rng.random(len(x))<0.5
        a=[mle(np.sort(x[m]),lo,hi) for lo,hi in WIN]; b=[mle(np.sort(x[~m]),lo,hi) for lo,hi in WIN]
        P(r,tag," ".join("%.2f/%.2f(d=%.2f,sig=%.2f)"%(u[0],v[0],u[0]-v[0],np.hypot(u[1],v[1])) for u,v in zip(a,b)))
P("\n== contamination: nearest heavier (non-tier-0) DM particle from the DM centre, and heavy mass within 160/320 pc")
for r in ("L29p1","L29q20","L29q15"):
    for tag in ("1e+09","1e+10"):
        f=glob.glob(F+"/conv_dm/data/%s__snap_nH%s_z*.contam"%(r,tag))[0]; L=[l.split() for l in open(f)]
        base=L[0]; heavy=[l for l in L[1:]]
        dm=min(float(l[2].split("=")[1]) for l in heavy); m1=[l[0] for l in heavy if float(l[2].split("=")[1])==dm][0]
        n160=sum(int(l[6].split("=")[1]) for l in heavy); n320=sum(int(l[7].split("=")[1]) for l in heavy)
        P(r,tag,"tier0 %s N<10pc=%s | nearest heavier %.1f pc (%s) | heavier within 160 pc: %d, within 320 pc: %d"%(base[0],base[4].split("=")[1],dm,m1,n160,n320))
P("\n== ratios to p1 (shell 1/6 dex) and Poisson-weighted mean in 0.058-0.185 pc, 1e9 snapshots")
E=10**np.arange(np.log10(0.058),np.log10(0.185)+1e-9,np.log10(0.185/0.058)/6)
ref=get("L29p1","1e+09")
for r in ("L29q20","L29q15"):
    d=get(r,"1e+09"); n,rho=hist_rho(d["rdm"],E); n1,rho1=hist_rho(ref["rdm"],E)
    q=rho.sum()/rho1.sum(); P(r,"/p1 mass in 0.058-0.185 pc: %.3f  (N=%d,%d)"%(q,n.sum(),n1.sum()))
    for lo,hi in ((0.03,0.058),(0.058,0.185),(0.185,1),(1,10)):
        a=np.searchsorted(d["rdm"],[lo,hi]); b=np.searchsorted(ref["rdm"],[lo,hi]); P("   M(%g-%g pc) %s/p1 = %.3f"%(lo,hi,SHORT[r],np.diff(a)[0]/np.diff(b)[0]))
out.close()
