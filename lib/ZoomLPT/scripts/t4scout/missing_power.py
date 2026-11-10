import numpy as np, json, sys
d = np.loadtxt('/zpool/nvme/data/tabel_scratch/zoomlpt/wpF/ic512_z30/input_powerspec.txt')
k, P = d[1:,0], d[1:,5]
def W(x): return np.where(x<1e-3, 1-x**2/10, 3*(np.sin(x)-x*np.cos(x))/x**3)
lk = np.log(k)
def sig2(R, kmin=0, kmax=np.inf, C=1.0):
    m = (k>=kmin)&(k<=kmax)
    # trapezoid in ln k
    f = k**3*P*W(k*R)**2/(2*np.pi**2)
    return C*np.trapz(np.where(m,f,0), lk)
C = 0.8090**2/sig2(8.0)
L=2.0; kf=2*np.pi/L; kny=np.pi*512/L
out = {'C':C,'kf':kf,'kny':kny}
rows=[]
for name,R in [('1 R_L(1e5)',5.7e-3),('R_L(2.4e5; 32 part)',(3*32*(L/512)**3/(4*np.pi))**(1/3)),('2 R_L',11.4e-3),('5 R_L',28.5e-3),('10 R_L',57e-3),('20 R_L',0.114),('50 R_L',0.285)]:
    s=sig2(R,C=C); lo=sig2(R,0,kf,C=C); hi=sig2(R,kny,np.inf,C=C)
    rows.append((name,R*1e3,np.sqrt(s),lo/s,hi/s))
    print(f"{name:22s} R={R*1e3:7.2f} kpc/h  sigma(z=0)={np.sqrt(s):.3f}  frac(k<kf)={lo/s:.4f}  frac(k>kNyq)={hi/s:.4f}")
# n_eff and nu at R_L(1e5)
R=5.7e-3; eps=1e-3
s_p=np.sqrt(sig2(R*(1+eps),C=C)); s_m=np.sqrt(sig2(R*(1-eps),C=C))
neff=-3-2*(np.log(s_p)-np.log(s_m))/(np.log(1+eps)-np.log(1-eps))
D30=0.0413029; s30=np.sqrt(sig2(R,C=C))*D30
print(f"1e5 Msun: sigma(R_L,z=30)={s30:.3f}  nu={1.686/s30:.2f}  n_eff={neff:.2f}")
# sigma^2 of box-mean: lowest modes: sigma(L-scale) 
print('sigma TH at R=L/2 (z=0):', np.sqrt(sig2(1.0,C=C)))
# also the variance removed from the mean of box: missing power below kf for TH at 1 Mpc/h

def S(R, r, kmin=0.0, kmax=np.inf):
    m = (k>=kmin)&(k<=kmax)
    f = k**3*P*W(k*R)*W(k*r)/(2*np.pi**2)
    return C*np.trapz(np.where(m,f,0), lk)
print("\nExpected mean delta_lin(<r) given delta_lin(<R_L)=1.686 (z-extrapolated), TH-TH conditional mean, R_L=5.7 kpc/h (1e5 Msun):")
R=5.7e-3
for mult in (2,5,10,20,50):
    r=mult*R
    full = 1.686*S(R,r)/S(R,R); box = 1.686*S(R,r,kf)/S(R,R,kf)
    print(f"  {mult:3d} R_L: full-P {full:.3f}   box (k>=kf) {box:.3f}")
