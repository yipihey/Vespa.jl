# P1d item 2: nested solver vs the unigrid spectral solution of the same universe (psi1, psi2 over several nested levels).
#   julia --project=.. -t 8 p1d_unigrid.jl MODE [kw...]
#   MODE = ref        compute and cache the unigrid reference psi1, psi2 (spectral, 3/2 rule) from MUSIC's unigrid delta (p1d/uni9)
#   MODE = restricted nested hierarchy = block means of the unigrid delta (isolates the solver); ARGS: hdeg pad_cells
#   MODE = music      real MUSIC nested delta (p1d/nest9, levelmin 6 -> 9) end to end
include(joinpath(@__DIR__, "deep_validate.jl")); include(joinpath(@__DIR__, "..", "..", "src", "deepdisp.jl")); using .DeepDisp; using Serialization
FFTW.set_num_threads(1); LinearAlgebra.BLAS.set_num_threads(8)
const P1D = "/zpool/nvme/data/tabel_scratch/deepzoom/p1/p1d"
const LMAX = 9
function read_rho9(h5; nb=4)
    h5open(h5) do f
        a = permutedims(read(f[@sprintf("level_%03d_DM_rho", LMAX)]), (3, 2, 1)); Array{Float64,3}(a[nb+1:end-nb, nb+1:end-nb, nb+1:end-nb])
    end
end
blockmean(A, b) = (n = size(A) .÷ b; reshape(sum(reshape(A, b, n[1], b, n[2], b, n[3]); dims=(1, 3, 5)), n...) ./ b^3)
function build_hier(δ9, lmin, xs9; n9=48, pad=8)
    st = Dict(LMAX => Int.(xs9) .- n9 ÷ 2); nn = Dict(LMAX => (n9, n9, n9))
    for l in LMAX-1:-1:lmin+1
        fs, fn = st[l+1], nn[l+1]
        lo = fs .÷ 2 .- pad; hi = (fs .+ fn) .÷ 2 .+ pad; lo = 2 .* fld.(lo, 2); hi = 2 .* cld.(hi, 2)
        st[l] = lo; nn[l] = Tuple(hi .- lo)
    end
    lv = DLevel[]
    for l in lmin:LMAX
        b = 2^(LMAX - l)
        if l == lmin
            push!(lv, DLevel(l, (0, 0, 0), size(δ9) .÷ b, blockmean(δ9, b)))
        else
            s, n = st[l], nn[l]; r = ntuple(d -> s[d]*b+1:(s[d]+n[d])*b, 3)
            push!(lv, DLevel(l, Tuple(Int64.(s)), n, blockmean(δ9[r...], b)))
        end
    end
    return lv
end
function load_ref()
    f = joinpath(P1D, "ref_psi.jls")
    if isfile(f); return deserialize(f); end
    δ = read_rho9(joinpath(P1D, "uni9", "ic.hdf5"))
    t = @elapsed (ψ, T, ψ2, S) = DeepDisp.solve_periodic(δ, BOX)
    @printf("reference solve %.0f s (delta rms %.4f)\n", t, std(δ))
    out = (δ=δ, ψ=ψ, ψ2=ψ2); serialize(f, out); return out
end
function compare(res, lv, ref, xs9; label="")
    @printf("== %s\n", label)
    for (k, r) in enumerate(res)
        l = r.l; b = 2^(LMAX - l); h = BOX / 2.0^l
        k == 1 && continue
        rr = ntuple(d -> r.start[d]*b+1:(r.start[d]+r.n[d])*b, 3)
        c = Tuple(Int(xs9[d] ÷ b) - r.start[d] + 1 for d in 1:3)
        out = String[]
        for (nm, A, B) in (("psi1", ref.ψ, r.ψ), ("psi2", ref.ψ2, r.ψ2))
            rel = zeros(r.n..., 3); mine = B
            for d in 1:3
                m = blockmean(A[rr..., d], b); rel[:, :, :, d] = m .- m[c...]
            end
            # radius bins in level cells around the target
            ii = [sqrt(sum(((i, j, kk) .- c) .^ 2)) for i in 1:r.n[1], j in 1:r.n[2], kk in 1:r.n[3]]
            half = minimum(r.n) / 2
            line = String[]
            for (lo, hi) in ((0, 0.25), (0.25, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 5.0))
                m = (ii .>= lo * half) .& (ii .< hi * half)
                count(m) == 0 && continue
                e = sqrt(sum(abs2, (mine .- rel)[repeat(m, 1, 1, 1, 3)]) / count(m)); v = sqrt(sum(abs2, rel[repeat(m, 1, 1, 1, 3)]) / count(m))
                push!(line, @sprintf("[%.2f,%.2f):%.1e", lo, hi, e / v))
            end
            push!(out, nm * " " * join(line, " "))
            # distance from the nearest patch face (cells): the edge-ring accuracy
            dist = [min(i - 1, r.n[1] - i, j - 1, r.n[2] - j, kk - 1, r.n[3] - kk) for i in 1:r.n[1], j in 1:r.n[2], kk in 1:r.n[3]]
            eline = String[]
            for (lo, hi) in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1000))
                m = (dist .>= lo) .& (dist .< hi); count(m) == 0 && continue
                e = sqrt(sum(abs2, (mine .- rel)[repeat(m, 1, 1, 1, 3)]) / count(m)); v = sqrt(sum(abs2, rel[repeat(m, 1, 1, 1, 3)]) / count(m))
                push!(eline, @sprintf("%d-%d:%.1e", lo, hi - 1, e / v))
            end
            k >= length(res) - 1 && push!(out, "  edge-dist(" * nm * ") " * join(eline, " "))
        end
        @printf("  L%d n=%s  %s\n", l, r.n, join(out, "  ||  "))
    end
end
mode = ARGS[1]
if mode == "ref"
    load_ref()
elseif mode == "restricted"
    ref = load_ref(); hdeg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 16; padc = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 8
    xs9 = (256, 256, 256); lv = build_hier(ref.δ, 5, xs9; pad=padc)
    @printf("layout: %s\n", join(["L$(l.l):$(l.n)@$(l.start)" for l in lv], " "))
    t = @elapsed res = solve_deep(lv, BOX, xs9; hdeg)
    @printf("solve %.0f s (hdeg=%d, pad=%d)\n", t, hdeg, padc)
    compare(res, lv, ref, xs9; label="restricted unigrid delta, hdeg=$hdeg pad=$padc: relative error of frame-relative psi per radial bin (fraction of the half patch size)")
elseif mode == "music"
    ref = load_ref(); hdeg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 16
    dir = joinpath(P1D, "nest9"); lg = parse_log(dir); lv = read_deep(joinpath(dir, "ic.hdf5"), lg.shift, 6)
    f = lv[end]; xs9 = Int64.(f.start) .+ f.n .÷ 2
    t = @elapsed res = solve_deep(lv, BOX, xs9; hdeg)
    @printf("layout: %s\nsolve %.0f s\n", join(["L$(l.l):$(l.n)@$(l.start)" for l in lv], " "), t)
    compare(res, lv, ref, xs9; label="MUSIC nested delta (end to end), hdeg=$hdeg")
end
