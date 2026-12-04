# R7: the CACHED production inside-tier output (src_in.jls, NestedSources) vs the CPU block-local harness at the same cells.  usage: julia -t 8 --project=../p10 cmp_srcin.jl <src_in.jls> <meta> <ddchain dir> <l0> <lt> [side=64]
using Serialization, Printf, Statistics, Random, FFTW, ZoomLPT, Panphasia, KernelAbstractions
include(joinpath(@__DIR__, "blocklocal.jl")); using .BlockLocal
const BL = BlockLocal; Random.seed!(3); FFTW.set_num_threads(4)
sfile, dn, ddir, l0, lt = ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]), parse(Int, ARGS[5]); side = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 64
s = deserialize(sfile); il = findfirst(==(lt), s.levels); o = s.level_offsets[il]; n = s.level_sizes[il]; dx = s.level_dx[il]
ijk = floor.(Int, (s.q_ref .+ s.qrel[:, o+1:o+n]) ./ dx); lo0 = vec(minimum(ijk; dims=2)); hi0 = vec(maximum(ijk; dims=2)); nb = Tuple(hi0 .- lo0 .+ 1)
occ = zeros(Int32, nb); for e in 1:n; occ[ijk[1, e]-lo0[1]+1, ijk[2, e]-lo0[2]+1, ijk[3, e]-lo0[3]+1] += 1; end
C = zeros(Int32, nb .+ 1); C[2:end, 2:end, 2:end] = cumsum(cumsum(cumsum(occ; dims=1); dims=2); dims=3)
vol(a, b) = C[b[1]+1, b[2]+1, b[3]+1] - C[a[1], b[2]+1, b[3]+1] - C[b[1]+1, a[2], b[3]+1] - C[b[1]+1, b[2]+1, a[3]] + C[a[1], a[2], b[3]+1] + C[a[1], b[2]+1, a[3]] + C[b[1]+1, a[2], a[3]] - C[a[1], a[2], a[3]]
rng = Random.MersenneTwister(2); cube = nothing
for trial in 1:20000; e = rand(rng, 1:n); a = [ijk[1, e] - lo0[1] + 1, ijk[2, e] - lo0[2] + 1, ijk[3, e] - lo0[3] + 1] .- side ÷ 2; b = a .+ side .- 1; (all(a .>= 1) && all(b .<= nb)) || continue; vol(a, b) == side^3 && (global cube = a; break); end
cube === nothing && error("no populated $(side)^3 cube at L$lt")
lo = Tuple(cube .- 1 .+ lo0); println("L$lt cube ", side, "^3 at lattice lo = ", lo)
P = [zeros(side, side, side) for _ in 1:3]   # production psi1 (frame-relative, as stored), arrays (z, y, x)
for e in 1:n; i = ijk[1, e] - lo[1]; j = ijk[2, e] - lo[2]; k = ijk[3, e] - lo[3]; (0 <= i < side && 0 <= j < side && 0 <= k < side) || continue; for c in 1:3; P[c][k+1, j+1, i+1] = s.psi[1][c, o+e]; end; end
ch = BL.bl_context(dn; l_base=l0, order=1); d0 = deserialize(joinpath(ddir, @sprintf("L%02d.jls", l0)))
ab(A, V) = [Float64.(permutedims(A[:, :, :, k] .+ Float32(V[k]), (3, 2, 1))) for k in 1:3]; ch.base[l0] = (; lo=Tuple(Int.(ch.mt.lev[l0].p_abs)), psi=ab(d0.psi, d0.V), psi2=Vector{Array{Float64,3}}(), T=Vector{Array{Float64,3}}())
shift = [parse(Int, x) for x in split(strip(first(l for l in readlines(joinpath(dn, "meta.txt")) if startswith(l, "shift ")))[7:end])]; lh = Tuple(lo[a] + shift[a] * 2^(lt - 9) for a in 1:3)
println("harness lattice frame: lo + shift*2^(l-9) = ", lh, "  (shift ", shift, "; patch origin ", Tuple(ch.mt.lev[lt].p_abs), ")")
H = BL.fields_region(ch, lt, lh, lh .+ (side - 1), [:psi])[:psi]
plo = ntuple(a -> fld(lh[a], 2) - 3 - ch.S, 3); phi = ntuple(a -> fld(lh[a] + side - 1, 2) + 4 + ch.S, 3); plo, phi = BL.cubify(plo, phi)
pf = BL.fields_region(ch, lt - 1, plo, phi, [:psi])[:psi]; LPF = BL.lowpass(ch, pf, lt, lh, (side, side, side))            # the block-local low-pass of the parent alone: psi_l = LP + HP
dl = deserialize(joinpath(ddir, @sprintf("L%02d.jls", lt - 1))); Dl = [Float64.(permutedims(dl.psi[:, :, :, c] .+ Float32(dl.V[c]), (3, 2, 1))) for c in 1:3]
org1 = ch.mt.lev[lt-1].p_abs; i0 = ntuple(a -> fld(lh[a], 2) - org1[a] + 1, 3); DLB = [x[i0[3]:i0[3]+side÷2, i0[2]:i0[2]+side÷2, i0[1]:i0[1]+side÷2] for x in Dl]      # dense parent level over the cube footprint (for the piecewise-constant prolongation)
mr(x) = x .- mean(x); rms(x) = sqrt(mean(abs2, x)); sc = sum(sum(mr(P[c]) .* mr(H[c])) for c in 1:3) / sum(sum(abs2, mr(H[c])) for c in 1:3)
@printf("scale (production / harness, regression) = %.5f ; rms production %.4e, rms harness %.4e\n", sc, sqrt(sum(rms(mr(P[c]))^2 for c in 1:3)), sqrt(sum(rms(mr(H[c]))^2 for c in 1:3)))
R = [mr(P[c]) ./ sc .- mr(H[c]) for c in 1:3]; @printf("rel diff after scale: %.3e (abs %.3e in harness units)\n", sqrt(sum(rms(r)^2 for r in R) / sum(rms(mr(H[c]))^2 for c in 1:3)), sqrt(sum(rms(r)^2 for r in R)))
nn = side; han = [sin(π * (i - 0.5) / nn)^2 for i in 1:nn]; W = han .* reshape(han, 1, :) .* reshape(han, 1, 1, :); mm = [i <= nn ÷ 2 ? i : i - nn for i in 0:nn-1]; k1 = 2π .* mm ./ (nn * dx); kN = π / dx
kk = [sqrt(k1[i]^2 + k1[j]^2 + k1[k]^2) for i in 1:nn, j in 1:nn, k in 1:nn]
function hpr(f); out = 0.0; for x in f; F = fft(mr(x) .* W); F[kk .< kN / 8] .= 0; out += sum(abs2, ifft(F)) / length(F); end; sqrt(out); end
function dv(f); F = [fft(mr(x) .* W) for x in f]; [im * (k1[c] * F[1][a, b, c] + k1[b] * F[2][a, b, c] + k1[a] * F[3][a, b, c]) for a in 1:nn, b in 1:nn, c in 1:nn]; end
@printf("HP (k>kN/8) rms: production/scale %.3e , harness %.3e\n", hpr([p ./ sc for p in P]), hpr(H))
Dp = dv([p ./ sc for p in P]); Dh = dv(H)
for (lo_, hi_) in ((kN / 32, kN / 16), (kN / 16, kN / 8), (kN / 8, kN / 4), (kN / 4, kN / 2)); m = (kk .>= lo_) .& (kk .< hi_); pa = sum(abs2, Dh[m]); pb = sum(abs2, Dp[m]); pc = real(sum(Dh[m] .* conj.(Dp[m]))); @printf("  band [%.2f,%.2f) kN: P_production/P_harness %.3f , r %.4f\n", lo_ / kN, hi_ / kN, pb / pa, pc / sqrt(pa * pb)); end
Pn = [mr(p) ./ sc for p in P]; relto(X) = sqrt(sum(rms(Pn[c] .- mr(X[c]))^2 for c in 1:3) / sum(rms(mr(X[c]))^2 for c in 1:3))
@printf("src_in (scaled) vs: (a) full harness/dense psi_L = LP+HP: rel diff %.3e ; (b) LP only (HP dropped): rel diff %.3e ; HP-only part: |src_in - LP| rms %.3e vs |dense - LP| rms %.3e\n", relto(H), relto(LPF), sqrt(sum(rms(Pn[c] .- mr(LPF[c]))^2 for c in 1:3)), sqrt(sum(rms(mr(H[c]) .- mr(LPF[c]))^2 for c in 1:3)))
# (c) piecewise-constant prolongation of the dense parent (order-0): src_in vs it
PC = [zeros(side, side, side) for _ in 1:3]; for c in 1:3, k in 1:side, j in 1:side, i in 1:side; ii = (lh[1] + i - 1) - 2 * (fld(lh[1], 2)) ; PC[c][k, j, i] = 0.0; end
# pure base chain: the same recursion with ZERO HP noise at every level above the base (b-windowed L22 field prolonged to the level)
BL.NOHP[] = true; H0 = BL.fields_region(ch, lt, lh, lh .+ (side - 1), [:psi])[:psi]; BL.NOHP[] = false
@printf("src_in (scaled) vs pure base chain (HP=0 at all levels): rel diff %.3e ; vs full harness %.3e ; harness vs pure base chain %.3e\n", relto(H0), relto(H), sqrt(sum(rms(mr(H[c]) .- mr(H0[c]))^2 for c in 1:3) / sum(rms(mr(H[c]))^2 for c in 1:3)))
D0 = dv(H0)
for (lo_, hi_) in ((kN / 32, kN / 16), (kN / 16, kN / 8), (kN / 8, kN / 4), (kN / 4, kN / 2)); m = (kk .>= lo_) .& (kk .< hi_); pa = sum(abs2, D0[m]); pb = sum(abs2, Dp[m]); pc = real(sum(D0[m] .* conj.(Dp[m]))); pd = sum(abs2, Dh[m]); @printf("  band [%.2f,%.2f) kN: P_src/P_basechain %.3f , r(src, basechain) %.4f   (P_basechain/P_dense %.3f)\n", lo_ / kN, hi_ / kN, pb / pa, pc / sqrt(pa * pb), pa / pd); end
# --- chain slot check: src_in.psi[2] (the filtered chain B_2, S=64) vs the unfiltered and the filtered harness ---
using HDF5
tb = h5open("/zpool/nvme/data/tabel_scratch/deepzoom/gas/maskic/l26bl/table.h5", "r"); Bk = read(tb["growth"]["Bk"]); Bt = read(tb["growth"]["B"]); close(tb)
B2(k) = (u = log(clamp(k, Bk[1], Bk[end])); x = log.(Bk); i = clamp(searchsortedlast(x, u), 1, length(x) - 1); f = (u - x[i]) / (x[i+1] - x[i]); (1 - f) * Bt[i, 2] + f * Bt[i+1, 2])
println("B_2(k): k=1e-3 ", B2(1e-3), " k=100 ", B2(100.0), " k=400 ", B2(400.0), " k=3000 ", B2(3000.0), " k=2e4 ", B2(2e4))
chf = BL.bl_context(dn; l_base=l0, order=1, filt=B2, S=64); chf.base[l0] = ch.base[l0]       # NOTE: base psi is the unfiltered dense L22 (the filtered dense base would differ by B_2 at the base level only)
Hf = BL.fields_region(chf, lt, lh, lh .+ (side - 1), [:psi])[:psi]
P2 = [zeros(side, side, side) for _ in 1:3]; for e in 1:n; i = ijk[1, e] - lo[1]; j = ijk[2, e] - lo[2]; k = ijk[3, e] - lo[3]; (0 <= i < side && 0 <= j < side && 0 <= k < side) || continue; for c in 1:3; P2[c][k+1, j+1, i+1] = s.psi[2][c, o+e]; end; end
sc2 = sum(sum(mr(P2[c]) .* mr(Hf[c])) for c in 1:3) / sum(sum(abs2, mr(Hf[c])) for c in 1:3); P2n = [mr(p) ./ sc2 for p in P2]; rt(X, Y) = sqrt(sum(rms(X[c] .- mr(Y[c]))^2 for c in 1:3) / sum(rms(mr(Y[c]))^2 for c in 1:3))
@printf("slot 1 (unity, unfiltered) scaled: rel diff to harness-unfiltered %.3e, to harness-filtered %.3e\n", relto(H), rt(Pn, Hf))
@printf("slot 2 (B_2 filtered) scale %.3f scaled: rel diff to harness-filtered %.3e, to harness-unfiltered %.3e ; slot2 vs slot1 directly: %.3e\n", sc2, rt(P2n, Hf), rt(P2n, H), sqrt(sum(rms(P2n[c] .- Pn[c])^2 for c in 1:3) / sum(rms(Pn[c])^2 for c in 1:3)))
println("HP (k>kN/8) rms: slot1 ", hpr(Pn), " slot2 ", hpr(P2n), " harness-unfiltered ", hpr(H), " harness-filtered ", hpr(Hf))
