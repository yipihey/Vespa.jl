"""Adiabatic-contraction test (Blumenthal 86 / Gnedin 04, 11) from the measured initial state, DM-centred.  Reuses formulas of L29p0/ana/dmcheck/ac_dm/main.py."""
from figlib import *
from scipy.optimize import brentq
style()
Om,Ob=0.3085,0.0489; fb=Ob/Om; fc=1-fb; MPT=3.0265e-3
def Menc(r,M):
    k=M>0; lr=np.log(r[k]); lm=np.log(M[k])
    def f(x):
        x=np.log(np.asarray(x,float)); y=np.interp(x,lr,lm)
        y=np.where(x<lr[0],lm[0]+(x-lr[0])*(lm[1]-lm[0])/(lr[1]-lr[0]),y); y=np.where(x>lr[-1],lm[-1]+(x-lr[-1])*(lm[-1]-lm[-2])/(lr[-1]-lr[-2]),y)
        return np.exp(y)
    return f
def tgyr(z):
    from scipy.integrate import quad
    return quad(lambda zz:1/((1+zz)*np.sqrt(Om*(1+zz)**3+(1-Om))),z,np.inf)[0]*977.8/(100*0.6766)*1e9
rhobar=lambda z:Om*2.775366e11*0.6766**2*(1+z)**3/1e18
def csv_state(f):
    hd=open(f).readline(); kv=dict(x.split("=") for x in hd[1:].split()); d=np.genfromtxt(f,delimiter=",",names=True,skip_header=1)
    return dict(z=float(kv["z"]),nH=float(kv["nHmax"]),r=d["r_hi"],Mdm=fc*d["Mdm_in"],Mg=d["Mgas_in"],lo=d["r_lo"])   # true DM mass, gas mass
def npz_state(run,tag):
    d=get(run,tag); r=d["rh"]; Md=d["Menc_d"]; Mg=d["Menc_g"]
    return dict(z=d["z"],nH=d["nH"],r=r,Mdm=Md,Mg=Mg,lo=d["rl"],N=d["N"],rdm=d["rdm"])
def contract(rf,Mdm_i,Mb_i,Mb_f,kind,RV):
    out=np.full(len(rf),np.nan)
    for n,r in enumerate(rf):
        if kind=="blum": Fn=lambda x:(lambda ri:ri*(Mdm_i(ri)+Mb_i(ri))-r*(Mdm_i(ri)+Mb_f(r)))(np.exp(x))
        else:
            A,w=kind; rbar=lambda q:A*RV*(q/RV)**w
            Fn=lambda x:(lambda ri:ri*(Mdm_i(rbar(ri))+Mb_i(rbar(ri)))-r*(Mdm_i(rbar(ri))+Mb_f(rbar(r))))(np.exp(x))
        xs=np.linspace(np.log(r)-6,np.log(r)+6,121); fs=[Fn(x) for x in xs]
        for a,b,fa,fbv in zip(xs[:-1],xs[1:],fs[:-1],fs[1:]):
            if fa*fbv<0: out[n]=Mdm_i(np.exp(brentq(Fn,a,b,xtol=1e-10))); break
    return out
KINDS=[("blum","Blumenthal+86","#CC79A7"),((0.85,0.8),"Gnedin+04","#E69F00"),((1.6,0.8),"Gnedin+11","#56B4E9")]
def predict(init,fin,E,RV):
    Mdm_i=Menc(init["r"],init["Mdm"]); Mb_i=Menc(init["r"],init["Mg"]); Mb_f=Menc(fin["r"],fin["Mg"]); out={}
    for kind,nm,c in KINDS:
        Mf=contract(E,Mdm_i,Mb_i,Mb_f,kind,RV); out[nm]=np.diff(Mf)/(4*np.pi/3*(E[1:]**3-E[:-1]**3))
    return out
def r200m(st):
    mean=(st["Mdm"]/fc)/(4*np.pi/3*st["r"]**3); k=st["r"]>20
    return np.exp(np.interp(np.log(200*rhobar(st["z"])),np.log(mean[k][::-1]),np.log(st["r"][k][::-1])))
