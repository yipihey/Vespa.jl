# Part B, CPU stage: species_gpu.jl's psi_s (dc, db, Gc, Gb; box units, padded MUSIC Poisson boxes) -> species.jls in the layout of species_ics.jl / r8/species_post.jl.
#   julia -t 32 --project=lib/ZoomLPT/scripts/p10 species_post.jl <psi dir (species_gpu.jl)> <noise dir (meta.txt)> <our ics dir (ics.h5, run.toml)> <ref species.jls (crop geometry)> <out dir>
# Definitions (identical to the R7 pipeline, see species_def.md):
#   psi_s[Mpc/h] = L * psi_box,  particle value = psi_s at the particle's cell (own level; covered cells as M2G_COVERED = fine (default) | mg, exactly as ics_write.jl)
#   mean_abs[s] = sum_p V_p psi_s(p) / sum V ;  v_bc = cf (mean_abs[Gb] - mean_abs[Gc]) ; d_b = mean_abs[db] - mean_abs[dc] ; v_cm = cf (mean_abs[Gc] - mean_abs[Gm]) ; Gm = (1-fb) Gc + fb Gb
#   crops (stored species db, Gb) on the reference crop windows:  sb = psi_db - mean_abs[dc] ;  vb = cf (psi_Gb - mean_abs[Gc]) [km/s] ;  rb = 1/det(I + d psi_db/dq) - 1 (4th-order central differences, species.jl)
#   CDM correction: x_new = x_ics + (dpm(dc) - dpm(dm)), p_new = p_ics + a0 cf/100 (dpm(Gc) - dpm(Gm)), dpm = particle-set mean removed;  kx, kp = calibration slopes vs the ICs.
using ZoomLPT, HDF5, Printf, Statistics, Mmap, TOML, LinearAlgebra, Serialization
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
ip = dense_ip === nothing ? (waitfile(joinpath(icsdir, "run.toml")); joinpath(icsdir, "ics.h5")) : dense_ip; d = dense_cells(ip); ic = ZL.read_deep_zoom_ics(ip)
a0 = ic.a_start; N = d.N; h = 0.67742; cf = ZL.TwoFluid.CLIGHT_KMS / h
R = deserialize(refsp); qref = Float64.(R.q_ref); org = ic.origin
ranges = Dict(l => findfirst(==(l), d.lev):findlast(==(l), d.lev) for l in d.levs)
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
    sparse = Lr.rb isa SPc.BlockArr
    # the reference (R7) crop windows can be larger than the minimal MUSIC boxes (L23/L24: 428^3, 452^3 vs the 16-cell-margin boxes): dense crops are CLIPPED to our box interior
    # (the finer crops that hold the tiers are untouched; the sampler falls back to the next coarser level outside a clipped crop); sparse (block) crops must fit.
    nn = collect(Lr.n); fst = collect(Float64.(Lr.first)); nclip = 0; keep0 = sparse ? BitArray(b !== nothing for b in Lr.rb.grid) : nothing; keep = keep0; Bk = sparse ? Lr.rb.B : 1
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
    cropgeo[l] = (; r0=Tuple(r0), n=Tuple(nn), first=Tuple(fst), dx, sparse, B=sparse ? Lr.rb.B : 0, keep=keep)
end
lg(@sprintf("reference crop windows inside our boxes (levels %d..%d) [%.1f s]", lamr0, lmax, time() - T0))
part = Dict{Symbol,Matrix{Float64}}(); crops = Dict{Symbol,Dict{Int,Any}}()
for s in (:Gc, :Gb, :dc, :db)
    waitfile(joinpath(psidir, "$(s).done"))
    P = zeros(3, N); store = s in (:db, :Gb); crops[s] = Dict{Int,Any}()
    cr = store ? Dict(l => Array{Float32,4}(undef, cropgeo[l].n..., 3) for l in lamr0:lmax) : nothing
    for c in 0:2
        prev = nothing
        for l in lmax:-1:lamr0
            st = true_start(meta, l); pn = meta.lev[l].pn; nl = 2^l; rr = ranges[l]
            dims = (pn[3] + 2NB, pn[2] + 2NB, pn[1] + 2NB)
            A = open(io -> Mmap.mmap(io, Array{Float32,3}, dims), joinpath(psidir, @sprintf("%s_%d_L%02d.f32", s, c, l)))
            if cmode == "fine" && prev !== nothing && l <= lmax - 2
                B = Array{Float32,3}(undef, dims); copyto!(B, A); pv, pst, ppn, pl = prev; n1 = 2^pl; hn = n1 ÷ 2
                Threads.@threads for i in 0:pn[1]-1
                    ri = mod(2 * mod(st[1] + i, nl) - pst[1], n1); ri >= hn && (ri -= n1); (ri >= 0 && ri + 1 < ppn[1]) || continue
                    for j in 0:pn[2]-1
                        rj = mod(2 * mod(st[2] + j, nl) - pst[2], n1); rj >= hn && (rj -= n1); (rj >= 0 && rj + 1 < ppn[2]) || continue
                        for k in 0:pn[3]-1
                            rk = mod(2 * mod(st[3] + k, nl) - pst[3], n1); rk >= hn && (rk -= n1); (rk >= 0 && rk + 1 < ppn[3]) || continue
                            a = 0.0
                            for dk in 0:1, dj in 0:1, di in 0:1; a += pv[rk+dk+1+NB, rj+dj+1+NB, ri+di+1+NB]; end
                            @inbounds B[k+1+NB, j+1+NB, i+1+NB] = Float32(a / 8)
                        end
                    end
                end
                A = B
            end
            Threads.@threads for e in rr
                i = mod(d.tt[1, e] - st[1], nl); j = mod(d.tt[2, e] - st[2], nl); k = mod(d.tt[3, e] - st[3], nl)
                @inbounds P[c+1, e] = Lbox * Float64(A[k+1+NB, j+1+NB, i+1+NB])
            end
            if store
                g = cropgeo[l]; r0 = g.r0; n = g.n; C = cr[l]
                Threads.@threads for kz in 1:n[3]
                    for jy in 1:n[2], ix in 1:n[1]
                        @inbounds C[ix, jy, kz, c+1] = Float32(Lbox * A[r0[3]+kz+NB, r0[2]+jy+NB, r0[1]+ix+NB])
                    end
                end
            end
            prev = (A, st, pn, l)
        end
    end
    part[s] = P
    if store
        for l in lamr0:lmax
            g = cropgeo[l]
            crops[s][l] = g.sparse ? SPc.to_blockarr(cr[l], g.B, g.keep) : cr[l]
        end
    end
    lg(@sprintf("  %s done [%.1f s]", s, time() - T0))
end
# (our ics.h5 is needed from here on)
if dense_ip !== nothing
    waitfile(joinpath(icsdir, "run.toml")); ic = ZL.read_deep_zoom_ics(joinpath(icsdir, "ics.h5")); lg(@sprintf("our ics.h5 read [%.1f s]", time() - T0))
end
Vw = ic.V ./ sum(ic.V)
mean_abs = Dict{Symbol,Vector{Float64}}(s => [sum(Vw .* part[s][a, :]) for a in 1:3] for s in (:dc, :db, :Gc, :Gb))
for (sm_, sc_, sb_) in ((:dm, :dc, :db), (:Gm, :Gc, :Gb))
    part[sm_] = (1 - fbar) .* part[sc_] .+ fbar .* part[sb_]; mean_abs[sm_] = (1 - fbar) .* mean_abs[sc_] .+ fbar .* mean_abs[sb_]
end
for s in (:dc, :db, :Gc, :Gb); lg(@sprintf("  %s: <psi> over the %d particles = (%.6e, %.6e, %.6e)", s, N, mean_abs[s]...)); end
dpm(s) = part[s] .- reshape([sum(Vw .* part[s][a, :]) for a in 1:3], 3, 1); slope(y, x) = sum(y .* x) / sum(x .* x)
dx_old = ic.xrel .- ic.q; kx = slope(vec(dx_old), vec(dpm(:dm))); kp = slope(vec(ic.prel), vec(dpm(:Gm)))
kx_lin = 1.0; kp_lin = a0 * cf / 100
lg(@sprintf("calibration: slope(x_old - q, psi[dm]) %.6f ; p_old vs psi[Gm]: K = %.6e, K/(a0 cf/100) = %.6f", kx, kp, kp / kp_lin))
xrel_new = ic.xrel .+ kx_lin .* (dpm(:dc) .- dpm(:dm)); prel_new = ic.prel .+ kp_lin .* (dpm(:Gc) .- dpm(:Gm))
vbc = cf .* (mean_abs[:Gb] .- mean_abs[:Gc]); db_shift = mean_abs[:db] .- mean_abs[:dc]; vcm = cf .* (mean_abs[:Gc] .- mean_abs[:Gm])
lg(@sprintf("v_bc = (%.6f, %.6f, %.6f) km/s, |v_bc| = %.4f ; d_b = (%.6e, %.6e, %.6e) ; v_cm = (%.6f, %.6f, %.6f)", vbc..., norm(vbc), db_shift..., vcm...))
levels = Dict{Int,Any}()
for l in lamr0:lmax
    g = cropgeo[l]; psib = crops[:db][l]; psiG = crops[:Gb][l]; sp = g.sparse
    shift(A, ref, k) = sp ? SPc.bmap(b -> (v = similar(b); for a in 1:3; v[:, :, :, a] = Float32.(k .* (Float64.(b[:, :, :, a]) .- ref[a])); end; v), A) :
                            (v = Array{Float32,4}(undef, size(A)...); for a in 1:3; v[:, :, :, a] = Float32.(k .* (Float64.(A[:, :, :, a]) .- ref[a])); end; v)
    rb = sp ? SPc.inv_jacobian_delta_blocks(psib, g.dx) : SPc.inv_jacobian_delta(psib, g.dx)
    levels[l] = (; l_amr=l - lamr0, level=l, dx=g.dx, first=g.first, n=g.n, rc=nothing, rb, rm=nothing, sc=nothing, sb=shift(psib, mean_abs[:dc], 1.0), sm=nothing, vc=nothing, vb=shift(psiG, mean_abs[:Gc], cf), vm=nothing)
    lg(@sprintf("  level %d crop %s sparse=%s [%.1f s]", l, string(g.n), sp, time() - T0))
end
sp = (; a0, cf, vbc, db_shift, vcm, kx, kp, kx_lin, kp_lin, fb=fbar, levels, xrel_new, prel_new, q_ref=Float64.(ic.q_c), RT=R.RT, lamr0, lmax, npart=N, validation=NamedTuple[],
      provenance="species_post.jl (MUSIC2 GPU port: species_gpu.jl, covered=$cmode)")
serialize(joinpath(outdir, "species.jls"), sp); lg("wrote ", joinpath(outdir, "species.jls"), @sprintf(" [%.1f s]", time() - T0))
println("===== EXIT 0 =====")
