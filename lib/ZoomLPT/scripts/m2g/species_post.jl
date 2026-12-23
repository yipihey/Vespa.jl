# Part B, CPU stage (OUT-OF-CORE since step 7: particle chunks + file-backed Mmap scratch, results identical to the in-core version): species_gpu.jl's psi_s (dc, db, Gc, Gb; box units, padded MUSIC Poisson boxes) -> species.jls in the layout of species_ics.jl / r8/species_post.jl.
#   julia -t 32 --project=lib/ZoomLPT/scripts/p10 species_post.jl <psi dir (species_gpu.jl)> <noise dir (meta.txt)> <our ics dir (ics.h5, run.toml)> <ref species.jls (crop geometry)> <out dir>
# Definitions (identical to the R7 pipeline, see species_def.md):
#   psi_s[Mpc/h] = L * psi_box,  particle value = psi_s at the particle's cell (own level; covered cells as M2G_COVERED = fine (default) | mg, exactly as ics_write.jl)
#   mean_abs[s] = sum_p V_p psi_s(p) / sum V ;  v_bc = cf (mean_abs[Gb] - mean_abs[Gc]) ; d_b = mean_abs[db] - mean_abs[dc] ; v_cm = cf (mean_abs[Gc] - mean_abs[Gm]) ; Gm = (1-fb) Gc + fb Gb
#   crops (stored species db, Gb) on the reference crop windows:  sb = psi_db - mean_abs[dc] ;  vb = cf (psi_Gb - mean_abs[Gc]) [km/s] ;  rb = 1/det(I + d psi_db/dq) - 1 (4th-order central differences, species.jl)
#   CDM correction: x_new = x_ics + (dpm(dc) - dpm(dm)), p_new = p_ics + a0 cf/100 (dpm(Gc) - dpm(Gm)), dpm = particle-set mean removed;  kx, kp = calibration slopes vs the ICs.
using ZoomLPT, HDF5, Printf, Statistics, Mmap, TOML, LinearAlgebra, Serialization
using HDF5: attributes
const ZL = ZoomLPT; const SPc = ZL.Species; const NB = 4
include(joinpath(@__DIR__, "..", "p12", "tiered.jl"))
include(joinpath(@__DIR__, "ics_common.jl"))
include(joinpath(@__DIR__, "..", "p13b", "lin13.jl"))
psidir, noisedir, icsdir, refsp, outdir = ARGS[1:5]; mkpath(outdir)
# 6th arg (optional): the DENSE reference ics.h5 -- the particle layout, V and origin are identical to ours, so the gathers (the bulk of the work) start before our ics.h5 exists (overlap with ics_write.jl / the GPU);
# calibration and the CDM correction wait for <icsdir>/run.toml (written last by ics_write.jl).
dense_ip = length(ARGS) >= 6 ? ARGS[6] : nothing
waitfile(f; poll=2.0) = (while !isfile(f); sleep(poll); end)
LOG = open(joinpath(outdir, "species_post.log"), "a"); lg(args...) = (s = string(args...); println(s); println(LOG, s); flush(LOG))
cmode = get(ENV, "M2G_COVERED", "fine"); cmode in ("mg", "fine") || error("M2G_COVERED")   # "mg": the dumps as written (ic_all.jl with M2G_COVERED=fine already did the recursion on the device)
T0 = time(); lg("== species_post ", psidir, " covered=", cmode)
mt = Dict(split(l)[1] => parse(Int, split(l)[2]) for l in eachline(joinpath(psidir, "meta.txt"))); lamr0 = mt["lamr0"]; lmax = mt["lmax"]
meta = read_m2g_meta(noisedir); Lbox = meta.L
ip = dense_ip === nothing ? (waitfile(joinpath(icsdir, "run.toml")); joinpath(icsdir, "ics.h5")) : dense_ip; lay = open_layout(ip)      # streamed layout (chunked qidx/qrel reads): no N-sized arrays
a0 = lay.a_start; N = lay.N; h = 0.67742; cf = ZL.TwoFluid.CLIGHT_KMS / h
"crop windows of an HDF5 file written by firststars/export_crops.jl, with the fields of the serialized geometry"
read_crops(f) = h5open(f, "r") do h
    at(g, k) = read(attributes(g)[k]); lv = Dict{Int,Any}()
    for k in keys(h); g = h[k]; sp = at(g, "sparse") == 1
        lv[parse(Int, k[2:end])] = (; dx=at(g, "dx"), first=Tuple(at(g, "first")), n=Tuple(Int.(at(g, "n"))), sparse=sp, B=Int(at(g, "B")), keep=sp ? BitArray(read(g["keep"]) .== 1) : nothing); end
    (; q_ref=at(h, "q_ref"), RT=at(h, "R_T"), levels=lv, geom_only=true)
end
R = endswith(refsp, ".h5") ? read_crops(refsp) : deserialize(refsp); GEOMONLY = hasproperty(R, :geom_only)      # a geometry cache (spec_geom_cache.jl) stands in for the 25 GB reference species.jls
qref = Float64.(R.q_ref); org = lay.origin
bg, lt = load_lin13(); fbar = lt.bg.Ωb / (lt.bg.Ωb + lt.bg.Ωc)
# crop windows of the reference (first cell index relative to our Poisson box start, by level)
cropgeo = Dict{Int,Any}()
for l in lamr0:lmax
    Lr = R.levels[l]; dx = Lr.dx; nl = 2^l; st = true_start(meta, l); pn = meta.lev[l].pn; r0 = Vector{Int}(undef, 3)
    for a in 1:3
        Ic, fc = ZoomLPT._qcells(org, a, qref[a], l, dx)
        x = Lr.first[a] / dx + fc - 0.5; abs(x - round(x)) < 1e-6 || error("crop first cell not on our lattice (level $l axis $a: $x)")
        t0 = round(Int, x) + Ic; r = mod(t0 - st[a], nl); r >= nl ÷ 2 && (r -= nl); r0[a] = r
        r0[a] = r
    end
    sparse = GEOMONLY ? Lr.sparse : Lr.rb isa SPc.BlockArr
    # the reference (R7) crop windows can be larger than the minimal MUSIC boxes (L23/L24: 428^3, 452^3 vs the 16-cell-margin boxes): dense crops are CLIPPED to our box interior
    # (the finer crops that hold the tiers are untouched; the sampler falls back to the next coarser level outside a clipped crop); sparse (block) crops must fit.
    nn = collect(Lr.n); fst = collect(Float64.(Lr.first)); nclip = 0; keep0 = sparse ? (GEOMONLY ? Lr.keep : BitArray(b !== nothing for b in Lr.rb.grid)) : nothing; keep = keep0; Bk = sparse ? (GEOMONLY ? Lr.B : Lr.rb.B) : 1
    shiftb = [0, 0, 0]
    for a in 1:3
        lo = max(r0[a], 0); hi = min(r0[a] + nn[a], pn[a])
        if lo != r0[a] || hi != r0[a] + nn[a]
            hi > lo || error("crop of level $l axis $a outside our box")
            sh = sparse ? cld(lo - r0[a], Bk) * Bk : lo - r0[a]            # sparse crops: shift by whole blocks (the 8^3 block lattice stays aligned)
            fst[a] += sh * dx; nn[a] = hi - (r0[a] + sh); r0[a] += sh; shiftb[a] = sh ÷ Bk; nclip += 1
        end
    end
    if sparse && nclip > 0
        nb = cld.(nn, Bk); keep = falses(nb...)
        for I in findall(keep0)
            J = (I[1] - shiftb[1], I[2] - shiftb[2], I[3] - shiftb[3]); (all(a -> 1 <= J[a] <= nb[a], 1:3)) && (keep[J...] = true)
        end
        lg(@sprintf("  level %d sparse crop clipped: blocks kept %d of %d", l, count(keep), count(keep0)))
    end
    nclip > 0 && lg(@sprintf("  level %d crop clipped to our box: %s (reference %s)", l, string(Tuple(nn)), string(Tuple(Lr.n))))
    cropgeo[l] = (; r0=Tuple(r0), n=Tuple(nn), first=Tuple(fst), dx, sparse, B=sparse ? Bk : 0, keep=keep)
end
lg(@sprintf("reference crop windows inside our boxes (levels %d..%d) [%.1f s]", lamr0, lmax, time() - T0))

# ---------------------------------------------------------------------------------------------------------------------------------------------
# OUT-OF-CORE (step 7): per species the particle values psi (3 x N) are gathered level by level in particle chunks into a file-backed Float32 scratch (raw dump values; the Lbox scale is applied on use,
# giving the same Float64 products as the in-core code); every N-sized intermediate (V, the weighted products, the calibration products, xrel_new / prel_new) is a file-backed Mmap array, and the
# reductions are the same pairwise sum() calls over those arrays: all results identical to the in-core version.
# ---------------------------------------------------------------------------------------------------------------------------------------------
scr = joinpath(outdir, "scratch"); mkpath(scr); CH = 1 << 22
S = Dict{Symbol,Matrix{Float32}}(); crops = Dict{Symbol,Dict{Int,Any}}(); TPROF = Dict{String,Float64}()
for s in (:Gc, :Gb, :dc, :db)
    waitfile(joinpath(psidir, "$(s).done"))
    store = s in (:db, :Gb); crops[s] = Dict{Int,Any}()
    cr = store ? Dict(l => Array{Float32,4}(undef, cropgeo[l].n..., 3) for l in lamr0:lmax) : nothing
    Ss = scratch_array(joinpath(scr, "$(s).f32"), Float32, 3, N); S[s] = Ss
    bases(c1, l) = joinpath(psidir, @sprintf("%s_%d_L%02d", s, c1 - 1, l))
    onlev = store ? ((l, As, st, pn, nl) -> (g = cropgeo[l]; for c in 0:2; fill_crop!(cr[l], c, As[c+1], g.r0, g.n, Lbox, NB); end)) : nothing
    stream_gather(meta, lay, bases, 3; levels=collect(lmax:-1:lamr0), cmode, NB, on_level=onlev, tprof=TPROF, lmax) do l, rr, G, m
        o = first(rr) - 1
        Threads.@threads for e in 1:m
            @inbounds for c in 1:3; Ss[c, o+e] = Float32(G[c, e]); end
        end
    end
    if store
        for l in lamr0:lmax
            g = cropgeo[l]
            crops[s][l] = g.sparse ? SPc.to_blockarr(cr[l], g.B, g.keep) : cr[l]
        end
    end
    lg(@sprintf("  %s done [%.1f s] gc %.1f s compile %.1f s  prof %s", s, time() - T0, Base.gc_time_ns() / 1e9, Base.cumulative_compile_time_ns()[1] / 1e9, join([@sprintf("%s %.1f", k, v) for (k, v) in sort(collect(TPROF))], ", "))); empty!(TPROF)
end
# (our ics.h5 is needed from here on)
if dense_ip !== nothing; waitfile(joinpath(icsdir, "run.toml")); lg(@sprintf("our ics.h5 ready [%.1f s]", time() - T0)); end
ipo = joinpath(icsdir, "ics.h5")
lg(@sprintf("[prof] after gathers %.1f s", time() - T0))
"particle values of the chunk o+1:o+m (3 x m Float64, Lbox * Float64(stored Float32)); :dm / :Gm = (1-fb) A + fb B of the CDM / baryon values (the lin2! expression)"
# typed kernels behind function barriers (fbar, Lbox, Vf, sumV are untyped script globals: touching them inside the threaded loops dispatches per element)
function getP2_k!(out::Matrix{Float64}, A::Matrix{Float32}, B::Matrix{Float32}, ca::Float64, cb::Float64, Lb::Float64, o::Int, m::Int)
    Threads.@threads for e in 1:m
        @inbounds for c in 1:3; out[c, e] = ca * (Lb * Float64(A[c, o+e])) + cb * (Lb * Float64(B[c, o+e])); end
    end
    return out
end
function getP1_k!(out::Matrix{Float64}, A::Matrix{Float32}, Lb::Float64, o::Int, m::Int)
    Threads.@threads for e in 1:m
        @inbounds for c in 1:3; out[c, e] = Lb * Float64(A[c, o+e]); end
    end
    return out
end
function getP!(out::Matrix{Float64}, key::Symbol, o::Int, m::Int)
    if key === :dm || key === :Gm
        sc, sb = key === :dm ? (:dc, :db) : (:Gc, :Gb)
        return getP2_k!(out, S[sc], S[sb], Float64(1 - fbar), Float64(fbar), Float64(Lbox), o, m)
    end
    return getP1_k!(out, S[key], Float64(Lbox), o, m)
end
Vf = scratch_array(joinpath(scr, "V.f64"), Float64, N)            # V of every particle (copy of ic.V) and its sum, as Vw = V ./ sum(V)
ZL.deep_zoom_ics_chunks(ipo; chunk=CH) do r, blk; copyto!(view(Vf, r), blk.V); end
sumV = sum(Vf); lg(@sprintf("[prof] V scratch + sum %.1f s", time() - T0))
# Streamed pairwise sums: Base's sum(v::Vector{Float64}) is a fixed midpoint-split tree (mapreduce_impl) with @simd leaves; PSum reproduces it exactly
# for a virtual vector whose values arrive in index order (leaves of <= CH elements are buffered and summed with mapreduce_impl, which shifts
# exactly under an index offset), so the N-sized product vectors are never stored.
function psum_leaves!(out, a, b, B)
    if b - a + 1 <= B; push!(out, a:b); else; mid = (a + b) >> 1; psum_leaves!(out, a, mid, B); psum_leaves!(out, mid + 1, b, B); end
    return out
end
psum_combine(s, a, b, B, k) = b - a + 1 <= B ? (k[] += 1; s[k[]]) : (mid = (a + b) >> 1; x = psum_combine(s, a, mid, B, k); Base.add_sum(x, psum_combine(s, mid + 1, b, B, k)))
mutable struct PSum
    n::Int; B::Int; leaves::Vector{UnitRange{Int}}; buf::Vector{Float64}; li::Int; fill::Int; sums::Vector{Float64}
end
PSum(n, B) = (lv = psum_leaves!(UnitRange{Int}[], 1, n, B); PSum(n, B, lv, Vector{Float64}(undef, maximum(length, lv)), 1, 0, Float64[]))
function push_vals!(p::PSum, v::AbstractVector{Float64})
    i = 1; nv = length(v)
    while i <= nv
        len = length(p.leaves[p.li]); k = min(len - p.fill, nv - i + 1)
        copyto!(p.buf, p.fill + 1, v, i, k); p.fill += k; i += k
        if p.fill == len
            push!(p.sums, len < 16 ? sum(view(p.buf, 1:len)) : Base.mapreduce_impl(identity, Base.add_sum, p.buf, 1, len, Base.pairwise_blocksize(identity, Base.add_sum)))
            p.li += 1; p.fill = 0
        end
    end
    return p
end
function psum_total(p::PSum)
    length(p.sums) == length(p.leaves) || error("PSum: $(length(p.sums)) of $(length(p.leaves)) leaves")
    p.n < 16 && return sum(p.buf[1:p.n])
    return length(p.leaves) == 1 ? p.sums[1] : psum_combine(p.sums, 1, p.n, p.B, Ref(0))
end
Pa = Matrix{Float64}(undef, 3, CH); Pb = Matrix{Float64}(undef, 3, CH); Wb = [Vector{Float64}(undef, CH) for _ in 1:3]
function wprod_k!(Wb::Vector{Vector{Float64}}, Vf::Vector{Float64}, sV::Float64, P::Matrix{Float64}, c0::Int, m::Int)
    Threads.@threads for e in 1:m
        @inbounds begin
            w = Vf[c0+e-1] / sV
            for a in 1:3; Wb[a][e] = w * P[a, e]; end
        end
    end
    return nothing
end
function wmean(key::Symbol)            # [sum(Vw .* P[a, :]) for a in 1:3], products streamed into exact pairwise sums
    ps = [PSum(N, CH) for _ in 1:3]
    for c0 in 1:CH:N
        m = min(CH, N - c0 + 1); getP!(Pa, key, c0 - 1, m)
        wprod_k!(Wb, Vf, Float64(sumV), Pa, c0, m)
        for a in 1:3; push_vals!(ps[a], view(Wb[a], 1:m)); end
    end
    return [psum_total(ps[a]) for a in 1:3]
end
mean_abs = Dict{Symbol,Vector{Float64}}(s => wmean(s) for s in (:dc, :db, :Gc, :Gb))
for (sm_, sc_, sb_) in ((:dm, :dc, :db), (:Gm, :Gc, :Gb)); mean_abs[sm_] = (1 - fbar) .* mean_abs[sc_] .+ fbar .* mean_abs[sb_]; end
for s in (:dc, :db, :Gc, :Gb); lg(@sprintf("  %s: <psi> over the %d particles = (%.6e, %.6e, %.6e)", s, N, mean_abs[s]...)); end
mdm = wmean(:dm); mGm = wmean(:Gm); mdc = mean_abs[:dc]; mGc = mean_abs[:Gc]       # dpm(s) = part[s] - (V-weighted mean of part[s])
lg(@sprintf("[prof] means %.1f s", time() - T0))
xrel_new = scratch_array(joinpath(scr, "xrel_new.f64"), Float64, 3, N); prel_new = scratch_array(joinpath(scr, "prel_new.f64"), Float64, 3, N)
kx_lin = 1.0; kp_lin = a0 * cf / 100
# pass A: slope(x_old - q, dpm(dm)) = sum(vec(num)) / sum(vec(den)) (streamed exact pairwise sums over the 3N vec order) + xrel_new = xrel + k ((dc - mdc) - (dm - mdm));
# pass B: the same for p_old / Gm and prel_new
y_of(Xold, Q::Nothing, c, e) = @inbounds Xold[c, e]
y_of(Xold, Q::Matrix{Float64}, c, e) = @inbounds Xold[c, e] - Q[c, e]
function calib_kernel!(Tn, Td, Xnew, o::Int, m::Int, Xold::Matrix{Float64}, Q, Pdm::Matrix{Float64}, Pdc::Matrix{Float64}, mdc, mdm, k::Float64)
    Threads.@threads for e in 1:m
        @inbounds for c in 1:3
            y = y_of(Xold, Q, c, e); dmm = Pdm[c, e] - mdm[c]
            Tn[c, e] = y * dmm; Td[c, e] = dmm * dmm
            Xnew[c, o+e] = Xold[c, e] + k * ((Pdc[c, e] - mdc[c]) - dmm)
        end
    end
    return nothing
end
Tnb = Matrix{Float64}(undef, 3, CH); Tdb = Matrix{Float64}(undef, 3, CH)
function calib_pass!(Xnew, which::Symbol, mdc, mdm, k)      # which = :x (CDM dc / dm, numerator xrel - q), :p (Gc / Gm, numerator prel); returns the slope
    kc, km = which === :x ? (:dc, :dm) : (:Gc, :Gm); pn = PSum(3N, 3CH); pd = PSum(3N, 3CH)
    ZL.deep_zoom_ics_chunks(ipo; chunk=CH) do r, blk
        o = first(r) - 1; m = length(r); getP!(Pa, km, o, m); getP!(Pb, kc, o, m)
        calib_kernel!(Tnb, Tdb, Xnew, o, m, which === :x ? blk.xrel : blk.prel, which === :x ? blk.q : nothing, Pa, Pb, mdc, mdm, k)
        push_vals!(pn, view(vec(Tnb), 1:3m)); push_vals!(pd, view(vec(Tdb), 1:3m))
    end
    return psum_total(pn) / psum_total(pd)
end
kx = calib_pass!(xrel_new, :x, mdc, mdm, kx_lin)
kp = calib_pass!(prel_new, :p, mGc, mGm, kp_lin)
lg(@sprintf("calibration: slope(x_old - q, psi[dm]) %.6f ; p_old vs psi[Gm]: K = %.6e, K/(a0 cf/100) = %.6f", kx, kp, kp / kp_lin))
vbc = cf .* (mean_abs[:Gb] .- mean_abs[:Gc]); db_shift = mean_abs[:db] .- mean_abs[:dc]; vcm = cf .* (mean_abs[:Gc] .- mean_abs[:Gm])
lg(@sprintf("v_bc = (%.6f, %.6f, %.6f) km/s, |v_bc| = %.4f ; d_b = (%.6e, %.6e, %.6e) ; v_cm = (%.6f, %.6f, %.6f)", vbc..., norm(vbc), db_shift..., vcm...))
lg(@sprintf("[prof] means+calibration+xrel_new %.1f s", time() - T0))
function shift_array(A, ref, k)       # k .* (A - ref[a]) per component, Float32 (own locals: bmap calls this from several threads)
    out = similar(A, Float32)
    for a in 1:3; out[:, :, :, a] = Float32.(k .* (Float64.(A[:, :, :, a]) .- ref[a])); end
    return out
end
levels = Dict{Int,Any}()
for l in lamr0:lmax
    g = cropgeo[l]; psib = crops[:db][l]; psiG = crops[:Gb][l]; sp = g.sparse
    shift(A, ref, k) = sp ? SPc.bmap(blk -> shift_array(blk, ref, k), A) : shift_array(A, ref, k)
    rb = sp ? SPc.inv_jacobian_delta_blocks(psib, g.dx) : SPc.inv_jacobian_delta(psib, g.dx)
    levels[l] = (; l_amr=l - lamr0, level=l, dx=g.dx, first=g.first, n=g.n, rc=nothing, rb, rm=nothing, sc=nothing, sb=shift(psib, mean_abs[:dc], 1.0), sm=nothing, vc=nothing, vb=shift(psiG, mean_abs[:Gc], cf), vm=nothing)
    crops[:db][l] = nothing; crops[:Gb][l] = nothing; l % 2 == 0 && GC.gc(false)          # the crop is consumed (rb, sb, vb are new arrays)
    lg(@sprintf("  level %d crop %s sparse=%s [%.1f s]", l, string(g.n), sp, time() - T0))
end
sp = (; a0, cf, vbc, db_shift, vcm, kx, kp, kx_lin, kp_lin, fb=fbar, levels, xrel_new, prel_new, q_ref=Float64.(lay.q_c), RT=R.RT, lamr0, lmax, npart=N, validation=NamedTuple[],
      provenance="species_post.jl (MUSIC2 GPU port: species_gpu.jl, covered=$cmode)")
lg(@sprintf("[prof] levels (rb, shifts) done %.1f s", time() - T0)); serialize(joinpath(outdir, "species.jls"), sp); lg("wrote ", joinpath(outdir, "species.jls"), @sprintf(" [%.1f s]", time() - T0))
close(lay.h); rm(scr; recursive=true, force=true)
println("===== EXIT 0 =====")
