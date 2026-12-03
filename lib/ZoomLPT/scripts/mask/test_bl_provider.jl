# R7: the BlockLocal provider wrapper at the provider interface vs the dense chain (saved `dd_chain.jl` results).  Base level (dense) = l0 taken from the saved files + T from dd_chain_T.jl.
# usage: julia -t 16 --project=../p10 test_bl_provider.jl <meta dir> <dd_chain dir> <TDIR> <l_base> <ltarget list> [ne=20000]
using Serialization, Printf, Statistics, Random
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; Random.seed!(4)
dn, ddir, tdir, l0 = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]); tl = parse.(Int, split(ARGS[5], ",")); ne = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 20000
ctx = BL.bl_context(dn; l_base=l0, order=2)
d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0))); tb = deserialize(joinpath(tdir, @sprintf("T%02d.jls", l0)))
ab(A, V) = [permutedims(A[:, :, :, c] .+ Float32(V[c]), (3, 2, 1)) for c in 1:3]
ctx.base[l0] = (; lo=Tuple(Int.(ctx.mt.lev[l0].p_abs)), psi=[Float64.(x) for x in ab(d0.psi, d0.V)], psi2=[Float64.(x) for x in ab(d0.psi2, d0.V2)], T=[Float64.(permutedims(tb.T[:, :, :, q], (3, 2, 1))) for q in 1:6])
prov = BL.bl_provider(x -> error("dense provider not used"), ctx)
Vloc = Dict{Int,Any}(); Vden = Dict{Int,Any}()
for l in tl
    dd = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l))); n = dd.n; org = ctx.mt.lev[l].p_abs
    ctr = ntuple(a -> div(n[a], 2), 3); lo = ntuple(a -> ctr[a] - 24, 3)                         # array indices of a 48^3 region around the centre
    sel = Int64[]; while length(sel) < ne; i = lo[1] + rand(0:47); j = lo[2] + rand(0:47); k = lo[3] + rand(0:47); push!(sel, i + n[1] * (j + n[2] * k) + 1); end; sel = unique(sel)
    ld = (; level=l, dx=dd.dx, n=n, sel=sel, q_ref=dd.q_ref, shift=(0, 0, 0))
    t0 = time(); r = prov(ld); tt = time() - t0; Vloc[l] = r[3]; Vden[l] = dd.V
    N = prod(n); d1 = reshape(dd.psi, :, 3); d2 = reshape(dd.psi2, :, 3)
    ref1 = Float64.(permutedims(d1[sel, :])); ref2 = Float64.(permutedims(d2[sel, :]))
    nrm(x) = sqrt(mean(abs2, x)); mm(x) = x .- mean(x, dims=2)
    @printf("L%d, %d cells, %.0f s: psi1' rms diff / rms = %.2e (mean-removed %.2e, mean offset %.2e of rms) | psi2' %.2e (mean-removed %.2e, offset %.2e) | V diff %.2e (psi1 rms %.2e), V2 diff %.2e\n", l, length(sel), tt,
            nrm(r[1] .- ref1) / nrm(ref1), nrm(mm(r[1]) .- mm(ref1)) / nrm(mm(ref1)), nrm(mean(r[1] .- ref1, dims=2)) / nrm(mm(ref1)), nrm(r[2] .- ref2) / nrm(ref2), nrm(mm(r[2]) .- mm(ref2)) / nrm(mm(ref2)),
            nrm(mean(r[2] .- ref2, dims=2)) / nrm(mm(ref2)), nrm(r[3] .- dd.V), nrm(mm(ref1)), nrm(r[4] .- dd.V2))
end

ls = sort(collect(keys(Vloc)))
for i in 2:length(ls); a, b = ls[i-1], ls[i]
    dl = Vloc[b] .- Vloc[a]; dd_ = Vden[b] .- Vden[a]; @printf("frame step V_%d - V_%d: local %s dense %s difference %.2e (|V_%d| %.2e, level-%d psi1 rms in the region %.2e)\n", b, a, string(round.(dl, sigdigits=3)), string(round.(dd_, sigdigits=3)), sqrt(sum(abs2, dl .- dd_)), b, sqrt(sum(abs2, Vden[b])), b, 0.0)
end
for l in ls; @printf("V_%d: local-dense %s\n", l, string(round.(Vloc[l] .- Vden[l], sigdigits=3))); end
