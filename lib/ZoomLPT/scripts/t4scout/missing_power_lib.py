import numpy as np
d = np.loadtxt('/zpool/nvme/data/tabel_scratch/zoomlpt/wpF/ic512_z30/input_powerspec.txt')
k, P = d[1:,0], d[1:,5]; lk = np.log(k)
def W(x): return np.where(x<1e-3, 1-x**2/10, 3*(np.sin(x)-x*np.cos(x))/x**3)
kf = 2*np.pi/2.0
def _S(R, r, kmin=0.0):
    m = k>=kmin
    return np.trapz(np.where(m, k**3*P*W(k*R)*W(k*r)/(2*np.pi**2), 0), lk)
def box_expected(R, rs, dbar_D1, D):
    """Conditional mean of D*dbar(<r) given D*dbar(<R) = D*dbar_D1 ... returns (box-truncated, full-P), TH-TH Gaussian conditional mean normalised at R."""
    out_box = np.array([_S(R,r,kf)/_S(R,R,kf) for r in rs]); out_full = np.array([_S(R,r)/_S(R,R) for r in rs])
    return D*dbar_D1*out_box, D*dbar_D1*out_full
