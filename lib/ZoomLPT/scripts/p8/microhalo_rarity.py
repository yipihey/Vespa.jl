import numpy as np
from scipy.special import erf, erfc
from scipy.integrate import quad
d=np.loadtxt('/zpool/nvme/data/tabel_scratch/deepzoom/p8/tf/tf_cdm_z1000_m100_T30.txt')
k=d[:,0]; dc=d[:,1]*k**2           # delta_c(k) at z=1000 for R=1 (shape only)
ns=0.9665; kp=0.05/0.6766           # pivot in h/Mpc
D2=dc**2*(k/kp)**(ns-1)             # Delta^2 shape (A_s absorbed)
lnk=np.log(k)
def sig2_tophat(R):
    x=k*R; W=3*(np.sin(x)-x*np.cos(x))/x**3
    return np.trapz(D2*W**2,lnk)
A=1.509e-3**2/sig2_tophat(8.0)      # normalise sigma8(z=1000)
D2*=A
S_cum=np.concatenate([[0],np.cumsum(0.5*(D2[1:]+D2[:-1])*np.diff(lnk))])  # sharp-k S(<k)
def S_of_R(R, c=2.5): return np.interp(np.log(c/R), lnk, S_cum)
p=np.log(19.40)/np.log(1001/31)     # smooth-baryon growth exponent, D ~ a^p
g=lambda z: ((1001)/(1+z))**p
RL=1.2e-6; dcrit=1.686; tau=0.4
VL=4/3*np.pi*RL**3; Nvol=(1024.0)**3/VL
print(f"sigma(R_L) at z=1000 = {np.sqrt(S_of_R(RL)):.3e}; nu(z_c=30) = {dcrit/g(30)/np.sqrt(S_of_R(RL)):.2f}")
print("z_coll z_end Rreg/RL | B_env   B_c    | P(per R_L vol)  N_in_1Gpc^3")
for zc in (60,40,30):
  for zend in (zc,):
    for rr in (3,10,30,100):
      SL=S_of_R(RL); Sr=S_of_R(rr*RL); dS=SL-Sr
      Be=tau/g(zend); Bc=dcrit/g(zc)
      if Bc<=0: continue
      # absorbing barrier Be up to Sr (method of images), then reach >= Bc at SL
      pd=lambda x: (np.exp(-x*x/(2*Sr))-np.exp(-(2*Be-x)**2/(2*Sr)))/np.sqrt(2*np.pi*Sr)
      f=lambda x: pd(x)*0.5*erfc((Bc-x)/np.sqrt(2*dS))
      P,_=quad(f,-12*np.sqrt(Sr),Be,limit=400)
      print(f"{zc:5d} {zend:5d} {rr:6d}   | {Be:.4f} {Bc:.4f} | {P:.3e}      {P*Nvol:.2e}")
# reference: unconditional P(delta_L>=Bc) and typical environment
for zc in (60,40,30):
  SL=S_of_R(RL); Bc=dcrit/g(zc); print(f"z_c={zc}: unconditional P(>=Bc) = {0.5*erfc(Bc/np.sqrt(2*SL)):.3e}, nu={Bc/np.sqrt(SL):.2f}")
print("\nvariance added between R and R_L (fraction of sigma^2(R_L)):")
SL=S_of_R(RL)
for rr in (3,10,30,100,300,1000,3000,1e4):
    print(f"  R = {rr:>6} R_L : (S_L - S_R)/S_L = {(SL-S_of_R(rr*RL))/SL:.3f}")
print("\nlarger R_reg:")
for zc in (40,30):
  for rr in (300,1000,3000,10000):
      Sr=S_of_R(rr*RL); dS=SL-Sr; Be=tau/g(zc); Bc=dcrit/g(zc)
      pd=lambda x: (np.exp(-x*x/(2*Sr))-np.exp(-(2*Be-x)**2/(2*Sr)))/np.sqrt(2*np.pi*Sr)
      f=lambda x: pd(x)*0.5*erfc((Bc-x)/np.sqrt(2*dS))
      P,_=quad(f,-12*np.sqrt(Sr),Be,limit=400)
      print(f"  z_c=z_end={zc} R_reg={rr:>6} R_L: P = {P:.3e}, N(1 Gpc^3) ~ {P*Nvol:.2e}, nu_jump=(Bc-Be)/sqrt(dS) = {(Bc-Be)/np.sqrt(dS):.1f}")
