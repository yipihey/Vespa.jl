# P6b P4a common definitions: the T4 box, its embedding in a 128 h^-1Mpc PANPHASIA universe, and the spec of the embedded B1 zoom.
using Printf
const P4A_ROOT = "/zpool/nvme/data/tabel_scratch/deepzoom/p6b"
const T4_ROOT = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpL"
# T4: [Panph1,L9,(211,347,431),S1,CH-999,VESPA_T4_L1], 1 h^-1Mpc, level 9 = 512^3.  PANPHASIA coordinates run 0 .. 2^L - 2 (the last cell of an axis is refused: "iz_abs + iz_per out of range"),
# so the level-2 cube (1,2,3) named in the task is INVALID.  The smallest valid 128 h^-1Mpc universe containing the T4 cell is the periodic cube of two level-3 cells:
const DESC_T4 = "[Panph1,L9,(211,347,431),S1,CH-999,VESPA_T4_L1]"
const DESC_U128 = "[Panph1,L3,(3,5,5),S2,CH-999,VESPA_P4A_U128]"
const T4_CELL = (211, 347, 431)                        # level-9 cell of the T4 box
const U_ORIGIN = (3, 5, 5)                             # level-3 origin of the universe cube; its side is S = 2 level-3 cells = 128 h^-1Mpc (level-9 cells are 1 h^-1Mpc)
const OFFSET = ntuple(a -> T4_CELL[a] - U_ORIGIN[a] * 2^6, 3)       # (19, 27, 111) h^-1Mpc: the T4 box origin inside the universe
const T4_B1_QC = (0.36847401, 0.58944111, 0.44943008)  # B1 Lagrangian centre in the T4 box (wpL/targets.h5)
const T4_B1_RL = 0.013280948549574931                  # R_L (volume) [h^-1Mpc]
const CENTRE_U = ntuple(a -> OFFSET[a] + T4_B1_QC[a], 3)
const COSMO_T4 = (; Omega_m=0.3099, Omega_L=0.6901, Omega_b=0.048891054, H0=67.742, sigma_8=0.8102, n_s=0.96822)
