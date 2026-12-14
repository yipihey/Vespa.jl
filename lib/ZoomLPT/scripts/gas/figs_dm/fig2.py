from figlib import *
style()
RUNS=["L29q20","L29p1","L29q15"]
W=10**0.1673   # = 0.185/0.126 window width, same as the paper's windows
cs=10**np.arange(np.log10(0.025),np.log10(2.0)+1e-9,1/24)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.1),sharey=True,gridspec_kw=dict(wspace=0.05))
OUTT={}
for ax,tag,ttl in ((axs[0],"1e+09","(a) $n_{\\rm H,max}\\simeq1.1\\times10^{9}$ cm$^{-3}$"),(axs[1],"1e+10","(b) $n_{\\rm H,max}\\simeq2\\times10^{10}$ cm$^{-3}$")):
    for i,(lo,hi,al,e) in enumerate(PAPER): ax.axvspan(lo,hi,color="0.88" if i%2 else "0.80",lw=0,zorder=0)
    ax.axhline(2,color="k",lw=0.6,ls=(0,(1,2)),zorder=1); ax.axhline(1,color="0.6",lw=0.5,ls=(0,(1,2)),zorder=1)
    for r in RUNS:
        d=get(r,tag); res=np.array([mle(d["rdm"],c/np.sqrt(W),c*np.sqrt(W)) for c in cs])
        ok=np.isfinite(res[:,0])&(res[:,2]>=300)
        ax.fill_between(cs[ok],(res[:,0]-res[:,1])[ok],(res[:,0]+res[:,1])[ok],color=COL[r],alpha=0.22,lw=0,zorder=2)
        ax.plot(cs[ok],res[ok,0],color=COL[r],lw=1.2,zorder=3,label="%s ($\\epsilon$=%g pc; $n_{\\rm H}$=%.2f$\\times10^{%d}$, $z$=%.4f)"%(SHORT[r],SOFT[r],d["nH"]/10**int(np.log10(d["nH"])),int(np.log10(d["nH"])),d["z"]))
        if SOFT[r]>0.027: ax.plot([SOFT[r]],[0.68],marker="^",color=COL[r],ms=5,mec="k",mew=0.3,clip_on=False,zorder=5)
        OUTT[(r,tag)]=[mle(d["rdm"],lo,hi) for lo,hi,_,_ in PAPER]+[mle(d["rdm"],PAPER_COMMON[0],PAPER_COMMON[1])]
    for i,(lo,hi,al,e) in enumerate(PAPER):
        ax.errorbar([np.sqrt(lo*hi)],[al],xerr=[[np.sqrt(lo*hi)-lo],[hi-np.sqrt(lo*hi)]],yerr=[e],fmt="s",color="k",ms=4.2,mfc="w",mew=1.0,elinewidth=1.0,capsize=2,zorder=6,
            label="Bhowmick+ ($10^{12}$ GeV cm$^{-3}$)" if i==0 else None)
    ax.set_xscale("log"); ax.set_xlim(0.025,2.0); ax.set_ylim(0.6,3.4); ax.set_xlabel("$r$ [pc, proper]  ($\\blacktriangle$: softening $\\epsilon$)")
    ax.set_title(ttl,fontsize=8,loc="left"); ax.legend(loc="upper right",fontsize=6.2,handlelength=1.5,labelspacing=0.25,borderaxespad=0.3)
    ax.text(1.9,1.94,"isothermal $\\alpha=2$",fontsize=6.8,va="top",ha="right",color="k")
axs[0].set_ylabel(r"$\alpha=-d\ln\rho_{\rm DM}/d\ln r$  (unbinned MLE)")
save(fig,"fig2_local_slope")
import json
json.dump({"%s|%s"%k:[[float(x) for x in t] for t in v] for k,v in OUTT.items()},open(OUT+"/fig2_windows.json","w"),indent=1)
for k,v in OUTT.items(): print(k," | ".join("%.2f+-%.2f(n=%d)"%t for t in v))
