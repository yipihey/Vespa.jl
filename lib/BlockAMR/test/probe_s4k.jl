# probe_s4k.jl — first evolve event at which a run with a level moved to the host inside a step (budget 0, first resident level 4, fixture 4c) differs from the all-resident run (diagnostic, not part of the suite)
ENV["BAM_EZ4K_SEL"] = "none"; ENV["BAM_EZ4K_FX"] = "3"
let t = readlines(joinpath(@__DIR__, "test_evolve_s4k.jl")); i = findfirst(startswith("let sel"), t)
    include_string(Main, join(t[1:i-1], "\n"), joinpath(@__DIR__, "test_evolve_s4k.jl"))
end
function _pk_rec(f)
    ev = Any[]
    BA.EV_HOOK[] = (h, l, tag, inf) -> begin
        d = Dict{Any,Any}(:id => (l, tag, inf.nsub, inf.λ, inf.t), :st => [BA._isstreamed(x) for x in h.levels], :nstep => copy(h.nstep))
        for lv in h.levels
            isempty(lv.live) && continue
            og = [Tuple(Int.(lv.meta[q].origin)) for q in lv.live]; pm = sortperm(og); d[(Int(lv.l), :origin)] = og[pm]
            for k in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi, :dm)
                a = try; Array(BA.hostpool(h, lv, k)); catch; continue; end
                length(a) < maximum(lv.live) * lv.stride && continue
                full = [hash(a[(Int(s)-1)*lv.stride+1:Int(s)*lv.stride]) for s in lv.live][pm]
                act = [hash([a[(Int(s)-1)*lv.stride + ((kk + lv.ng) * lv.nd + (j + lv.ng)) * lv.nd + (i + lv.ng) + 1] for kk in 0:lv.B-1 for j in 0:lv.B-1 for i in 0:lv.B-1]) for s in lv.live][pm]
                d[(Int(lv.l), k, :act)] = act; d[(Int(lv.l), k, :ghost)] = full
            end
        end
        push!(ev, d); nothing
    end
    try; f(); finally; BA.EV_HOOK[] = nothing; end
    ev
end
A = _pk_rec(() -> _ez4k_run("4c", 0)); B = _pk_rec(() -> _ez4k_run("4c", parse(Int, get(ENV, "PK_LR", "4")); budget = 0.0))
println("events ", length(A), " ", length(B))
for gh in (:act, :ghost)
    n = 0
    for (i, (x, y)) in enumerate(zip(A, B))
        bad = [(k, count(x[k] .!= y[k]), length(x[k])) for k in keys(x) if k isa Tuple && (k[end] === gh || k[end] === :origin) && haskey(y, k) && x[k] != y[k]]
        x[:id] == y[:id] || push!(bad, (:id, x[:id], y[:id]))
        i > 1 && B[i-1][:st] != y[:st] && println("  event $i ", y[:id], " streamed levels now ", findall(y[:st]) .- 1)
        isempty(bad) && continue
        println(gh, " event $i ", x[:id], " nstep ", x[:nstep], " differs: ", sort(bad; by = string)); (n += 1) >= 6 && break
    end
end
@test true
