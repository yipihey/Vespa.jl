# test_covmask_size.jl — the coverage mask a diagnostic gets from `_cov_mask!` must cover every slot of the level's pools and equal a freshly painted one, after steps whose rebuilds grew the pools
# (S4B, 25 Dec 2026: `leaf_sums` read past a 4928-slot mask after the finest levels grew inside a root step).  CPU, resident / mixed / streamed.
const _CMS_SRC = readlines(joinpath(@__DIR__, "test_evolve_s4k.jl"))
include_string(Main, join(_CMS_SRC[1:findfirst(startswith("let sel = n ->"), _CMS_SRC)-1], "\n"), joinpath(@__DIR__, "test_evolve_s4k.jl"))

function _cms_check(h, k, caps)
    for l in 0:length(h.levels)-1
        lev = h.levels[l+1]; isempty(lev.live) && continue
        nD = length(BA.hostpool(h, lev, :D)) ÷ lev.stride
        push!(get!(Vector{Int}, caps, l), lev.cap)
        cm = Array(BA._cov_mask!(h, l)); old = (get(lev.tabs, :covmask, nothing), get(lev.tabs, :covmask_key, nothing))
        delete!(lev.tabs, :covmask); delete!(lev.tabs, :covmask_key)
        fr = Array(BA._cov_mask!(h, l))
        size_ok = length(cm) >= nD * lev.stride
        act = [(Int(s) - 1) * lev.stride + i for s in lev.live for i in 1:lev.stride]
        same = maximum(act) <= length(cm) && cm[act] == fr[act]
        (size_ok && same) || @info "COVMASK" k l BA._isstreamed(lev) length(lev.live) lev.cap nD length(cm) ÷ lev.stride length(fr) ÷ lev.stride same
        @test size_ok; @test same
        lev.tabs[:covmask] = old[1]; lev.tabs[:covmask_key] = old[2]      # keep what the run had cached: staleness must be able to show up in the next step
    end
end
@testset "coverage mask after pool growth: fx $fx first resident level $lr" for fx in ("3", "4c", "4n"), lr in (0, 1, 3, _EZ4K_FX[fx].nl + 1)
    caps = Dict{Int,Vector{Int}}()
    _ez4k_run(fx, lr; before = (g, k) -> _cms_check(g.hier, k, caps))
    @info "caps" fx lr caps
end
