# P18f criteria, FROZEN 2026-11-20 before any production step

Order (T. Abel): P18b (`P18_level28_run.md` §8) with ONE finer force level: finest cell **0.061 kpc/h** (static level 7 at h_top 7.8125 kpc/h)
instead of 0.122 kpc/h (level 6). Same ICs (`deepzoom/p18/prep2`), same particles; only the force resolution of the tier-0 region changes.
Code: `blockamr-stream` after the merge of `stream-combo` (S8: streamed grid levels + streamed particles; Float64 deposits kept; S9 particle
bins OFF, unsupported with streamed grid levels). Data: `/zpool/nvme/data/tabel_scratch/deepzoom/p18f/`.

## Configuration (declared)
`P18_LSTAT_MAX=7` (tier 0, spacing 0.061 kpc/h, no longer capped), `P13C_NREF=4096` (= 512 x 8: dthresh = 4096/8^7 = 512/8^6, identical),
NDYN = 0, `P18_STREAM=6,7` (the S8 benchmark streamed its two finest levels, 7 and 8, on the h_top 15.6 kpc/h ICs; the same two finest here),
`P18_CHUNK=16384`, K = 3, `P17_PSTREAM=4194304,3`, `BAM_TOPDEP64=1`, tracker `P15_RSEL=0.008` (8 kpc/h), `P17_BRACKET_MIN=3e5`, outputs
z = 30, 20, 18, 17, 16, 15.5, z_start = 200 -> 15.5, checkpoints every 100 steps, `JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB`, flock on `gpu.lock`.
Projection (S8): ~40 GiB device, ~318 GB pinned, ~32 s/step, ~4.1 GPU-h. **Cost gate:** if the projection from the first ~40 steps exceeds
4.5 GPU-h, the run is stopped at the first M_200m >= 1e6 Msun crossing. Total budget about 5 GPU-h (incl. tests).

## Criteria: those of P18 (`P18_criteria_frozen.md`) and its P18b amendment, unchanged
K1 zero tier >= 1 particles within R_200m (all outputs + crossing); K2 grid mass drift <= 1e-4 and exact partition; K3 containment (u in (0,1),
Phi_ext ratio < 1, finite); K4 frame; K5 CoM; K6 tier violations <= 2 % per tier (same ICs: 0.63 % of P18, the tier-0/1 caps are the only
change); K7 MG health 0 capped / 0 reverted / 0 dense fallbacks per output interval; K8 outputs + crossing (step, z, N_200).
Note on the finer cell: K6 and the layout are those of the prep2 ICs with the cap lifted; the layout of tiers >= 2 is unchanged, tier 0 and 1
refine to level 7 instead of 6 (any new K6 value is reported at a_start).

## Reported, not gated: comparison with P18b (same particles, 2x coarser force)
The crossing (z, N_200); M_200m(z) at the outputs; profiles at matched mass (rho, M(<r)), the radius beyond which 0.061 and 0.122 agree within
10 %, the inner density ratio, the Power radius; substructure at fixed smoothing mass (`subs18.py`); profiles figure
`deepzoom/p18/figs/profiles_L28_force.jpg` (<= 1280 px JPEG). Expectation: M_200m and the crossing agree with P18b within ~2 % (the force
resolution acts inside the halo, not on the large-scale collapse); the inner cusp is denser at 0.061.
