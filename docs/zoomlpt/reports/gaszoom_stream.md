# GasZoom through the ADR-0009 `:stream` executor (branch `gaszoom-stream`)

Gap list: `deep_dm_plan.md` §4 (G1-G6).  Tests: CPU, NUMA node 4, 1 thread, `lib/BlockAMR/test/test_stream.jl` (bit-for-bit vs device).

## G1 — RK2 hydro on streamed levels: DONE (CPU bit-identical)
Two chunk passes per hydro substep (`_st_hydro_rk2!`, stream.jl): pass 1 = ghost fill + import of R face buffers + `stage_level!(R→O, w=0)` + fine/coarse C/F capture + export of O cross rectangles, stores O (+ R for a parent: its filled ghost frames persist, children's prolongation reads them); pass 2 = O ghost fill/import + `stage_level!(O→R, w=½)` + captures + K2 + chem + max signal.  Reference kernels run unchanged on chunk Levels.
Costs vs CTU: one extra pass, and O (+ species O) becomes a pinned host store for every streamed RK2 level (host +1x gas; packed leaf levels store packed O).  RK2 coarse capture for parents: `_st_capture_coarse_rk2!` (stream_parent.jl).  Re-stream (regrid) carries the O host keys.
Tests (`stream RK2: ...`): hydro, gas+gravity (MG, reflux), species+chem; leaf L2, parent L1, L1+L2; chunking variants; residency-debug.  All `==` device.
No scheme switch was needed (GasZoom stays RK2).
