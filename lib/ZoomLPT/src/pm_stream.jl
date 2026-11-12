# P10 (ADR-0008): GPU periodic parent PM for N^3 particles on an N^3 mesh, in-core or with particle chunks streamed from pinned host memory.
# Methods live in the CUDA extension (ext/pm_stream.jl, included by ZoomLPTCUDAExt).
#   pm = parent_pm(S, P; N, L, Ωm, a, lin, chunk = 0, budget = Inf, mesh_comps = :auto, poisson = nothing)
#   parent_pm_run!(pm, a_list; snapshots = Dict(step_index => callback))
# S, P: 3×N^3 Float32 host matrices (lattice order e = i + N j + N² k, 0-based i,j,k), S = displacement from the cell-centred Lagrangian lattice
# q = (i + 1/2) h in MESH units (cells), P = momentum a²dx/dt (H0 = 1), the same convention as `gpu_periodic`.
function parent_pm end
function parent_pm_run! end
function parent_pm_step_count end
function parent_pm_positions end
function parent_pm_state end
