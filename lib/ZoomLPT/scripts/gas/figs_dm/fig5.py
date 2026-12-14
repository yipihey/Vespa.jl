from figlib import *
style()
# L29p0 production-run tables
P0=F+"/L29p0/ana/dmcheck/results_raw.txt"
t1={};t2={}
for l in open(P0):
    s=l.split()
    if not s or not s[0].startswith("nH") or "DM" in l or "gas-pk" in l: continue
    if "|" in l:
        a,b=l.split("|"); s=a.split(); v=[float(x) for x in s[1:]]; t2[s[0]]=v   # r_N100 r_bin100 rP06 rP10 rP3_06 rP3_10 tage
    elif len(s)==8: t1[s[0]]=[float(x) for x in s[1:]]   # nHmax z tb dxmin off off10k R1000
keys=sorted(t1,key=lambda k:t1[k][0]); keys=[k for k in keys if k in t2]
nH=np.array([t1[k][0] for k in keys]); off=np.array([t1[k][4] for k in keys]); off10=np.array([t1[k][5] for k in keys])
dxm=np.array([t1[k][3] for k in keys]); rN100=np.array([t2[k][0] for k in keys]); rbin=np.array([t2[k][1] for k in keys]); rP06=np.array([t2[k][2] for k in keys]); rP10=np.array([t2[k][3] for k in keys])
rP3=np.array([t2[k][5] for k in keys])
fig,ax=plt.subplots(figsize=(3.5,3.5))
ax.axhspan(PAPER[0][0],PAPER[2][1],color="0.85",lw=0,zorder=0)
ax.axhline(PAPER[0][0],color="k",lw=0.9,ls=(0,(4,2)),zorder=1)
ax.axhline(SOFT["L29p0"],color="#CC79A7",lw=1.1,zorder=2)
ax.fill_between(nH,rP06,rP10,color="#E69F00",alpha=0.35,lw=0,zorder=2); ax.plot(nH,rP10,color="#E69F00",lw=1.2,zorder=3)
ax.plot(nH,rN100,"o-",color="k",ms=2.6,lw=0.9,zorder=3)
ax.plot(nH,off,"s--",color="k",ms=2.6,lw=0.9,zorder=3,mfc="w")
ax.plot(nH,dxm,":",color="0.35",lw=0.9,zorder=2)
# conv runs: markers for N100 and offsets at the matched snapshots
for r in ("L29p1","L29q20","L29q15"):
    x=[];yN=[];yo=[];yP=[]
    for t in tags(r):
        d=get(r,t); x.append(d["nH"]); yN.append(d["rdm"][99]); yo.append(d["off"]); yP.append(d["rP10"])
    ax.plot(x,yP,"x",color=COL[r],ms=3.8,mew=0.9,zorder=4); ax.plot(x,yN,"o",mfc="none",mec=COL[r],ms=3.2,mew=0.7,zorder=4)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5e3,7e10); ax.set_ylim(8e-5,0.4)
ax.set_xlabel(r"$n_{\rm H,max}$ [cm$^{-3}$]"); ax.set_ylabel("radius [pc, proper]")
ax.text(6e10,0.135,"fit windows 0.058-0.185 pc",fontsize=7,va="center",ha="right")
ax.text(6e10,0.0625,"0.058 pc",fontsize=6.8,va="bottom",ha="right")
ax.text(6e10,0.0455,"softening $\\epsilon\\approx0.05$ pc",color="#CC79A7",fontsize=7,va="top",ha="right")
ax.text(5.5e3,0.0235,"Power+03 $r_{\\rm P}$",color="#B07700",fontsize=7,va="bottom")
ax.text(2.3e6,0.0078,"$N(<r)=100$",color="k",fontsize=7,ha="left",va="top")
ax.text(1.6e5,0.037,"DM-gas offset",color="k",fontsize=7,va="bottom")
ax.text(6e10,1.7e-4,"gas $\\Delta x_{\\min}$",color="0.35",fontsize=7,ha="right",va="bottom")
ax.text(0.02,0.02,"lines: p0; $\\circ$ (N=100), $\\times$ ($r_{\\rm P}$): p1, q20, q15",transform=ax.transAxes,fontsize=6,ha="left",va="bottom",color="0.3")
sec=None
save(fig,"fig5_reliability")
print(dict(zip(keys,zip(nH,rN100,rP06,rP10,off))))
