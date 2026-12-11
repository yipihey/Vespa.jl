# test_pdiag.jl — in-pass envelope (particle_diag.jl) vs the host algorithm on a synthetic streamed HybridZoom.
using BlockAMR, Test, KernelAbstractions
const BE = isempty(ARGS) ? :cpu : Symbol(ARGS[1])
BE === :cuda && @eval using CUDA
const BA = BlockAMR
let src = read(joinpath(@__DIR__, "test_overlap.jl"), String)
    i = findfirst("function _run_hz", src).start
    include_string(@__MODULE__, src[1:i-1], "test_overlap_helpers")
end
using Random
_subset(n, frac) = (rng = Xoshiro(7); idx = shuffle(rng, findall(rand(rng, n) .< frac)); idx)
function _pd_run(; nsteps = 12, subset = false, grow = 1.02)
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = true, n = 20000)
    BA.enable_particle_stream!(hz; tile = 3000, K = 2)
    subset && (hz.fine_idx = BA.to_device(BA.backend(BE), Int32.(_subset(20000, 0.8)), Int32))
    a = 0.02; res = []
    for s in 1:nsteps
        a *= grow; BA.hybrid_step!(hz, a)
        e = BA.tier0_envelope(hz; q = 0.99)                # in-pass when seeded
        ENV["BAM_PASSDIAG"] = "0"; h = BA.tier0_envelope(hz; q = 0.99); ENV["BAM_PASSDIAG"] = "1"
        BA.pass_envelope_seed!(hz, h; idx = subset ? Array(hz.fine_idx) : nothing, src = hz.fine_idx)
        push!(res, (e, h))
    end
    return res, BA._PDIAG[BA._PSTREAM[hz]]
end
for subset in (false, true)
@testset "in-pass envelope == host (subset=$subset)" begin
    res, pd = _pd_run(; subset)
    for (e, h) in res[2:end]
        @test e.r == h.r
        @test maximum(abs.(e.center .- h.center)) < 1e-12
        @test e.n == h.n
    end
    @info "pdiag" subset pd.n_ok pd.n_fail pd.w
    @test pd.n_ok >= 8
end
end

# repeated reseeds with large per-step motion (early-z dlna): results stay exact; the re-seed keeps the previous motion record (have_prev)
@testset "in-pass envelope == host, large dlna reseeds" begin
    res, pd = _pd_run(; nsteps = 10, grow = 1.15)
    for (e, h) in res[2:end]
        @test e.r == h.r
        @test maximum(abs.(e.center .- h.center)) < 1e-12
        @test e.n == h.n
    end
    @info "pdiag large dlna" pd.n_ok pd.n_fail pd.have_prev
end

# core state: the core = the whole store; host reference = median / r10 of the host-gathered positions
function _core_host(hz, L, RCORE, idx)
    ps = BA._PSTREAM[hz]; BA._ps_flush!(ps); BA._ps_sync!(ps)
    h_ = ps.main.host; h = Dict(k => h_[k][idx] for k in (:px, :py, :pz))
    med(x) = (n = length(x); k = (n + 1) ÷ 2; vals = isodd(n) ? Float64[BA.kth_smallest_host(x, k)] : Float64[BA.kth_smallest_host(x, k), BA.kth_smallest_host(x, k + 1)]; sum(vals) / length(vals))
    cx = med(h[:px]); cy = med(h[:py]); cz = med(h[:pz]); n = length(h[:px])
    r = [sqrt((Float64(h[:px][i]) - cx)^2 + (Float64(h[:py][i]) - cy)^2 + (Float64(h[:pz][i]) - cz)^2) * L for i in 1:n]
    r10 = BA.kth_smallest_host(r, max(2, n ÷ 10)); (; r10, ρ10 = 0.1 * (RCORE / r10)^3, c = (cx, cy, cz))
end
@testset "in-pass core state == host" begin
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = true, n = 20000)
    BA.enable_particle_stream!(hz; tile = 3000, K = 2)
    L = 1.0; a = 0.02; nok = 0; idx = _subset(20000, 0.8)
    for s in 1:16
        a *= 1.02
        s % 2 == 0 && BA.arm_core_state!(hz)
        BA.hybrid_step!(hz, a)
        if s % 2 == 0
            h = _core_host(hz, L, 0.1, idx)
            e = BA.pass_core_state(hz; L, RCORE = 0.1, ncore = length(idx))
            if e !== nothing
                nok += 1
                @test e.r10 == h.r10 && e.c == h.c && e.ρ10 == h.ρ10
            end
            BA.pass_core_seed!(hz, h; L, idx)
        end
    end
    @info "core" nok
    @test nok >= 3
end

# HF core velocity: streamed passes vs a brute-force Float64 shrinking-sphere on the host-ordered arrays (pending ops applied by a flush)
for compact in (false, true)
@testset "pass_core_vel == host shrinking sphere (BAM_COMPACT=$compact)" begin
    ENV["BAM_COMPACT"] = compact ? "1" : "0"
    BA.set_overlap!(:s1)
    hz = _make_hz(BE; dyn = true, n = 20000)
    BA.enable_particle_stream!(hz; tile = 3000, K = 2)
    a = 0.02
    for s in 1:5; a *= 1.02; BA.hybrid_step!(hz, a); end
    compact && BA._ps_flush!(BA._PSTREAM[hz])                 # the member cache needs no pending ops
    c0 = (0.501, 0.499, 0.5005); rad0 = 0.1; HF_R = 0.02
    idx = _subset(20000, 0.8); r = BA.pass_core_vel(hz; c0, rad0, HF_R, idx)
    BA._ps_ready!(hz); h = BA._PSTREAM[hz].main.host
    px, py, pz = Float64.(h[:px][idx]), Float64.(h[:py][idx]), Float64.(h[:pz][idx])
    c = collect(Float64.(c0)); rad = rad0
    for _ in 1:40
        rad = max(HF_R, rad * 0.75); m = ((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2) .< rad^2
        c = [sum(px[m]) / count(m), sum(py[m]) / count(m), sum(pz[m]) / count(m)]; rad <= HF_R && break
    end
    m = ((px .- c[1]) .^ 2 .+ (py .- c[2]) .^ 2 .+ (pz .- c[3]) .^ 2) .< HF_R^2
    vref = ntuple(d -> sum(Float64.(h[(:vx, :vy, :vz)[d]][idx])[m]) / count(m), 3)
    @test r !== nothing && r.n == count(m)
    @test maximum(abs.(r.c .- c)) < 1e-12
    @test maximum(abs.(collect(r.v) .- collect(vref))) < 1e-12 * max(1, maximum(abs.(vref)))
    @info "hf" r.n r.c r.v
    ENV["BAM_COMPACT"] = "0"
end
end

# regression: the (k+1)-th order statistic of a large unsorted band (partialsort! leaves the tail unordered)
@testset "partialsort pair" begin
    using Random
    v = rand(Xoshiro(3), Float32, 2_000_000); j = 777_777
    s = sort(v); ab = partialsort!(copy(v), j:j+1)
    @test ab[1] == s[j] && ab[2] == s[j+1]
end
