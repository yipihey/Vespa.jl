# ic-l29: do lattice-relative / box-absolute Float32 positions lose precision against the compensated (px + cx) store?  Drift accumulation over K steps, errors in units of the particle spacing.
#   julia test_f32_positions.jl      L28 numbers: sim box 4 h^-1 Mpc, finest spacing 16384/2^28 Mpc/h = 1.5e-5 box, K ~ 3000 root steps z=200 -> 10, final displacement 0.3-10 spacings
using Random, Printf
Random.seed!(1)
K = 3000; res = Tuple[]
for (name, h) in (("tier0 (L28)", 1.5e-5), ("tier1 (L26)", 6.1e-5), ("L24", 2.4e-4), ("L20", 3.8e-3))
    n = 20000; q = 0.5 .+ (rand(n) .- 0.5) .* 200 .* h            # lattice positions within ~100 spacings of the box centre (tier 0 sits at the centre)
    for disp in (0.3, 3.0, 10.0)
        psi_tot = disp * h .* randn(n)
        inc = [psi_tot ./ K .* (0.5 + rand()) for _ in 1:1]       # per-step increment (varying weight, sum not exact: use the exact sum below)
        w = rand(K) .+ 0.5; w ./= sum(w)
        x64 = copy(q); xa = Float32.(q); xc = Float32.(q); cc = zeros(Float32, n); xr = zeros(Float32, n)      # absolute F32, compensated (px, cx), displacement-from-lattice F32
        for k in 1:K
            d = psi_tot .* w[k]
            x64 .+= d
            xa .= xa .+ Float32.(d)
            s = xc .+ Float32.(d); cc .= cc .+ ((xc .- s) .+ Float32.(d)); xc .= s                  # Kahan-style compensated update (the store's px + cx)
            xr .= xr .+ Float32.(d)                                                              # psi relative to the lattice point q (kept exactly in Float64 once)
        end
        e_abs = maximum(abs.(Float64.(xa) .- x64)) / h; e_cmp = maximum(abs.((Float64.(xc) .+ Float64.(cc)) .- x64)) / h; e_rel = maximum(abs.((Float64.(q) .+ Float64.(xr)) .- x64)) / h
        push!(res, (name, disp, e_abs, e_cmp, e_rel)); @printf("%-12s disp %5.1f h : max err / spacing  absolute F32 %.3e | px+cx %.3e | lattice-relative F32 %.3e\n", name, disp, e_abs, e_cmp, e_rel)
    end
end

println("absolute F32 fails (err > 0.05 spacing) for: ", join(unique(r[1] for r in res if r[3] > 0.05), ", "))
println("lattice-relative F32 fails (err > 0.05 spacing) for: ", join(unique(r[1] for r in res if r[5] > 0.05), ", "))
