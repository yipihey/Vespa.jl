# test_frame_follow.jl — time-dependent frame boost of the minihalo-following frame (set_frame_accel! / set_frame_boost!; docs/zoomlpt/reports/collapse_convergence.md).
# CPU, duck-typed state: only the frame/particle kinematics and the force bookkeeping are exercised (hydro Galilean invariance: test_baryon_frame.jl).
mutable struct _FakeHZ
    L::Float64; spec::Any; acc_valid::Bool; ax::Vector{Float32}; ay::Vector{Float32}; az::Vector{Float32}
end
_fake(n = 5; L = 2.0, Ωm = 1.0, ax = zeros(Float32, n)) = _FakeHZ(L, (; Ωm), true, copy(ax), zeros(Float32, n), zeros(Float32, n))
_eds_kick(a1, a2) = 2 * (sqrt(a2) - sqrt(a1)); _eds_drift(a1, a2) = 2 * (a1^-0.5 - a2^-0.5)

@testset "frame follow: no spurious force for a constant frame" begin
    hz = _fake(; ax = Float32[1, 2, 3, 4, 5] .* 1f-3)
    BlockAMR._DYNFRAME[hz] = BlockAMR.DynFrame(:l1, zeros(3), zeros(3), [1e-4, 0.0, 0.0], zeros(3))
    ax0 = copy(hz.ax); g0 = copy(BlockAMR._DYNFRAME[hz].g)
    BlockAMR.set_frame_accel!(hz, (0.0, 0.0, 0.0))
    @test hz.ax == ax0 && BlockAMR._DYNFRAME[hz].g == g0 && iszero(BlockAMR._DYNFRAME[hz].gx)
    gs = (; hz, gc = (; kick = _eds_kick))
    BlockAMR.set_frame_boost!(gs, (0.0, 0.0, 0.0), 0.02, 0.021)
    @test hz.ax == ax0 && BlockAMR._DYNFRAME[hz].g == g0
    d = BlockAMR._DYNFRAME[hz]; hzs = (; spec = (; alm_at = D -> [0, 0.3, -0.2, 0.1]), L = 2.0)       # the external l = 1 force itself is unchanged by a zero boost
    @test BlockAMR._dyn_external_accel!(hzs, d, 0.05) == [-0.1, -0.3, 0.2]
end

@testset "frame follow: fictitious force of an accelerating frame" begin
    L = 2.0; a = 0.02; an = 0.0212; Ωm = 1.0; dv = (3e-4, -2e-4, 1e-4)                      # code velocity change of the frame over the step
    hz = _fake(; L, Ωm, ax = Float32[1, 2, 3, 4, 5] .* 1f-3); ax0 = copy(hz.ax)
    BlockAMR._DYNFRAME[hz] = BlockAMR.DynFrame(:l1, zeros(3), zeros(3), [2e-4, 0.0, 0.0], zeros(3))
    gs = (; hz, gc = (; kick = _eds_kick)); d = BlockAMR._DYNFRAME[hz]; g_l1 = copy(d.g)
    BlockAMR.set_frame_boost!(gs, dv, a, an)
    kf = 1.5 * Ωm * _eds_kick(a, an)
    @test d.gx ≈ collect(dv) .* L ./ kf rtol = 1e-14
    @test d.g ≈ g_l1 .+ d.gx
    @test hz.ax ≈ ax0 .- Float32(d.gx[1] / L) rtol = 1e-6                                   # every particle feels -gx/L, uniformly
    @test (hz.ay[1], hz.az[3]) == (-Float32(d.gx[2] / L), -Float32(d.gx[3] / L))
    # the evaluation at the end of the step (hybrid_compute_accel!) re-derives g from the sources and must include gx
    hzs = (; spec = (; alm_at = D -> [0, 0.0, 0.0, 0.0]), L)
    @test BlockAMR._dyn_external_accel!(hzs, d, 0.05) ≈ d.gx
    # the KDK of the driver over the step: frame momentum +L dv, particle (window) velocity -dv, gas kick -kf gx/L = -dv
    pd = zeros(3); pv = zeros(3)
    am = sqrt(a * an); kf1 = 1.5 * Ωm * _eds_kick(a, am); kf2 = 1.5 * Ωm * _eds_kick(am, an)
    pd .+= kf1 .* d.g; pv .+= (-kf1 .* d.gx ./ L); pd .+= kf2 .* d.g; pv .+= (-kf2 .* d.gx ./ L)
    @test (pd .- (kf1 + kf2) .* g_l1) ≈ collect(dv) .* L rtol = 1e-12
    @test pv ≈ -collect(dv) rtol = 1e-12
    BlockAMR.set_frame_boost!(gs, (0.0, 0.0, 0.0), an, an * 1.01)                          # ends the boost: the cache returns to the l = 1 force
    @test isapprox(hz.ax, ax0; rtol = 1e-5) && d.g ≈ g_l1
end

@testset "frame follow: Galilean invariance of the kinematics (lab positions independent of the frame schedule)" begin
    L = 2.0; Ωm = 1.0; a0 = 0.02; a1 = 0.03; n = 40; as = exp.(range(log(a0), log(a1); length = n + 1))
    x0 = [0.1, -0.2, 0.3, 0.0, 0.25]; v0 = [1e-3, -2e-3, 0.5e-3, 3e-3, -1e-3]            # window positions (box units) and code velocities of 5 free particles + a frame force
    function run(schedule)                                   # schedule(i) -> code velocity change of the frame (3-tuple) over step i; the l = 1 force is constant
        hz = _fake(5; L, Ωm); BlockAMR._DYNFRAME[hz] = BlockAMR.DynFrame(:l1, zeros(3), zeros(3), zeros(3), zeros(3))
        gs = (; hz, gc = (; kick = _eds_kick)); d = BlockAMR._DYNFRAME[hz]; gl1 = [4e-4, -1e-4, 2e-4]
        x = copy(x0); v = copy(v0)
        d.g .= gl1; hz.ax .= -Float32(gl1[1] / L)         # particles feel -g_l1 / L (the l=1 force is removed by the frame)
        for i in 1:n
            a, an = as[i], as[i+1]; am = sqrt(a * an)
            BlockAMR.set_frame_boost!(gs, schedule(i), a, an)
            kf1 = 1.5 * Ωm * _eds_kick(a, am); kf2 = 1.5 * Ωm * _eds_kick(am, an)
            v .+= kf1 .* hz.ax; BlockAMR._dyn_kick_drift!(d, kf1, _eds_drift(a, an)); x .+= _eds_drift(a, an) .* v
            hz.ax .= Float32(-(gl1[1] + d.gx[1]) / L); d.g .= gl1 .+ d.gx          # force re-evaluation at a_next (includes gx)
            v .+= kf2 .* hz.ax; d.pd .+= kf2 .* d.g
        end
        return x .+ d.xd[1] / L, v .+ d.pd[1] / L, d      # lab position / velocity along axis 1 (box units, code velocity)
    end
    xl0, vl0, d0 = run(i -> (0.0, 0.0, 0.0))
    S(s) = (s = clamp(s, 0.0, 1.0); 3s^2 - 2s^3); ramp(i) = (6e-4 * (S((i - 5) / 20) - S((i - 6) / 20)), 0.0, 0.0)     # smoothstep increments of a 6e-4 frame velocity change (boost ramps up over 20 steps)
    xl1, vl1, d1 = run(ramp)
    @test d1.pd[1] != d0.pd[1]                               # the frame really moved differently
    @test maximum(abs.(xl1 .- xl0)) < 1e-6 * max(1, maximum(abs.(xl0)))      # lab positions identical (Float32 g accumulation aside)
    @test maximum(abs.(vl1 .- vl0)) < 1e-6
end
