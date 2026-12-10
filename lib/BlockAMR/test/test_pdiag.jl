# test_pdiag.jl — in-pass envelope (particle_diag.jl) vs the host algorithm on a synthetic streamed HybridZoom.
using BlockAMR, Test, KernelAbstractions
const BA = BlockAMR
let src = read(joinpath(@__DIR__, "test_overlap.jl"), String)
    i = findfirst("function _run_hz", src).start
    include_string(@__MODULE__, src[1:i-1], "test_overlap_helpers")
end
function _pd_run(; nsteps = 12, ref_check = true)
    BA.set_overlap!(:s1)
    hz = _make_hz(:cpu; dyn = true, n = 20000)
    BA.enable_particle_stream!(hz; tile = 3000, K = 2)
    a = 0.02; res = []
    for s in 1:nsteps
        a *= 1.02; BA.hybrid_step!(hz, a)
        e = BA.tier0_envelope(hz; q = 0.99)                # in-pass when seeded
        ENV["BAM_PASSDIAG"] = "0"; h = BA.tier0_envelope(hz; q = 0.99); ENV["BAM_PASSDIAG"] = "1"
        BA.pass_envelope_seed!(hz, h)
        push!(res, (e, h))
    end
    return res, BA._PDIAG[BA._PSTREAM[hz]]
end
@testset "in-pass envelope == host" begin
    res, pd = _pd_run()
    for (e, h) in res[2:end]
        @test e.r == h.r
        @test maximum(abs.(e.center .- h.center)) < 1e-12
        @test e.n == h.n
    end
    @info "pdiag" pd.n_ok pd.n_fail pd.w
    @test pd.n_ok >= 8
end
