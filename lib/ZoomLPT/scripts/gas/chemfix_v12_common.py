# chemfix_v12_common.py -- shared helpers for the v12 artificial-dissipation tests (gas dynamical friction / DM relaxation / adiabatic invariants).  CPU only.
# Inputs are the compact HDF5 dumps of chemfix_v12_snapdump.jl (snapshots: DM index/pos/mass + gas leaf cells) and chemfix_v12_ckptdm.jl (checkpoint DM: Float64 pos, velocity, index).
# Units: Msun, proper pc, km/s; G = 4.30091e-3 pc (km/s)^2/Msun; 1 pc/(km/s) = 0.97779 Myr.
import h5py, numpy as np
from scipy.integrate import quad
G = 4.30091e-3; MYR = 0.97779; KB_MH = 8.2544e-3          # k_B/m_H in (km/s)^2/K
EPS = 0.0079                                              # DM force-softening length used in the report, pc (cell of the DM-deposit level 36 is 0.0154 pc)
def t_myr(z, h=0.6766, Om=0.3111):
    """cosmic time [Myr], flat LCDM, matter + Lambda (radiation negligible at z ~ 22 for time differences)"""
    H0 = 100 * h / 3.0857e19 * 3.1557e13                      # Myr^-1
    f = lambda zz: 1 / ((1 + zz) * H0 * np.sqrt(Om * (1 + zz)**3 + 1 - Om))
    return quad(f, z, np.inf)[0]
class Snap:
    """snapshot dump (chemfix_v12_snapdump.jl)."""
    def __init__(self, path, rmax=None):
        f = h5py.File(path, "r"); A = dict(f.attrs); self.A = A; self.z = A["z"]; self.PC = A["PC"]; self.fb = A["fb"]; self.nHm = A["nHm"]; self.L = A["L"]
        self.idx = f["idx"][:]; self.pos = np.array([f[k][:] for k in "xyz"]).T; self.m = f["m"][:] / A["L"]**3   # V is in (Mpc/h)^3: mass = V Om rho_c / h
        self.r = np.sqrt((self.pos**2).sum(1)); self.cpeak = np.array(A["cpeak"])
        gx = np.array([f["g_" + k][:] for k in "xyz"]).T; self.gdx = f["g_dx"][:]; rho = f["g_rho"][:]
        self.gr = np.sqrt((gx**2).sum(1)); sel = self.gr < (rmax if rmax else 6.0)
        self.gpos = gx[sel]; self.gdx = self.gdx[sel]; self.grho = rho[sel]; self.gT = f["g_T"][:][sel]; self.gv = np.array([f["g_v" + k][:] for k in "xyz"]).T[sel]
        self.gl = f["g_l"][:][sel]
        self.gm = self.fb * self.grho * (self.gdx / self.PC)**3 * A["Mu"]; self.gnH = self.nHm * self.grho
        self.gr = np.sqrt((self.gpos**2).sum(1)); self.nHmax = A["nHmax"]
        self.rhog = self.gm / self.gdx**3                 # Msun/pc^3
    def gas_enc(self, rr):
        """enclosed gas mass: every cell sub-sampled 3^3 (cell-constant), cells further than 2 pc from the centre treated as points"""
        edges = np.concatenate([[0], rr, [np.inf]]); H = np.zeros(len(rr) + 1)
        o = (np.arange(3) + 0.5) / 3 - 0.5; oo = np.array(np.meshgrid(o, o, o, indexing="ij")).reshape(3, -1).T
        near = self.gr < 2.0 + 2 * self.gdx
        for s in range(0, near.sum(), 400000):
            ii = np.nonzero(near)[0][s:s + 400000]
            q = self.gpos[ii, None, :] + oo[None, :, :] * self.gdx[ii, None, None]
            rq = np.sqrt((q**2).sum(2)).ravel(); H += np.histogram(rq, bins=edges, weights=np.repeat(self.gm[ii] / 27, 27))[0]
        far = ~near; H += np.histogram(self.gr[far], bins=edges, weights=self.gm[far])[0]
        return np.cumsum(H)[:-1]
    def dm_enc(self, rr):
        o = np.argsort(self.r); cs = np.concatenate([[0], np.cumsum(self.m[o])]); return cs[np.searchsorted(self.r[o], rr, side="right")]
def spherical_phi(rgrid, Menc):
    """Phi(r) [(km/s)^2] on rgrid from the enclosed mass (Phi(r_max)=-G M(r_max)/r_max for the point-mass tail)"""
    f = G * Menc / rgrid**2; lr = np.log(rgrid)
    I = np.concatenate([[0], np.cumsum(0.5 * (f[1:] * rgrid[1:] + f[:-1] * rgrid[:-1]) * np.diff(lr))])    # int_{r0}^{r} G M/r'^2 dr'
    return -(I[-1] - I) - G * Menc[-1] / rgrid[-1]
def jeans_sr2(rg, rho, M, beta=0.0):
    """radial dispersion^2 from the spherical Jeans eq with constant anisotropy beta, rho and M on the log grid rg; boundary: rho sigma^2 -> 0 beyond rg[-1] (underestimates the outermost 20%)"""
    integrand = rho * G * M * rg**(2 * beta - 2) * rg                        # per d ln r
    I = np.concatenate([np.cumsum((0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(rg)))[::-1])[::-1], [0]])
    return I / (rho * rg**(2 * beta))
def shrink_centre(pos, m, r0=4.0, rend=0.3, nmin=100, c0=None):
    """DM-mass shrinking-sphere centre (pc, in the frame of `pos`): radius r0 -> rend in steps of 0.85, never below nmin particles; returns the centre"""
    c = np.zeros(3) if c0 is None else np.array(c0, float); rad = r0
    while True:
        s = ((pos - c)**2).sum(1) < rad**2
        if s.sum() < nmin: break
        c = (pos[s] * m[s, None]).sum(0) / m[s].sum()
        if rad <= rend: break
        rad = max(rad * 0.85, rend)
    return c
def recentre(S, c):
    S.pos = S.pos - c; S.gpos = S.gpos - c; S.r = np.sqrt((S.pos**2).sum(1)); S.gr = np.sqrt((S.gpos**2).sum(1))
