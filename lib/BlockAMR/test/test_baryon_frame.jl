# test_baryon_frame.jl — baryon rest frame of the two-fluid zoom (docs/zoomlpt/reports/baryon_frame.md): Galilean (numerical-diffusion) test, uniform gas shift, stream offset.
import ChemistryKernels
const CKb = ChemistryKernels
const BAb = BlockAMR

function _blob_run(BE, v; N = 32, nstep = 50, ρ = 0.16, e = 1.0e-3, amp = 0.5, σ = 2.5, λ = 2.2)
    hier = AMRHierarchy(; nbase = (N, N, N), B = 8, backend = BE, T = Float32, nsp = 2, gamma = 5/3, cfl = 0.3)
    init_base_level!(hier); build_level_tables!(hier, 0)
    sp = (CKb.encode_log2sp(1.0f-3), CKb.encode_log2sp(1.0f-9))
    set_gas_bc!(hier; rho = ρ, v = v, e = e, sp = sp)
    D = fill(ρ, N^3); E = fill(e, N^3); p0 = ρ * e
    for k in 1:N, j in 1:N, i in 1:N
        r2 = ((i - 0.5 - 6)^2 + (j - 0.5 - N / 2)^2 + (k - 0.5 - N / 2)^2) / σ^2
        d = ρ * (1 + amp * exp(-r2 / 2)); D[i + N * ((j - 1) + N * (k - 1))] = d; E[i + N * ((j - 1) + N * (k - 1))] = p0 / d   # isobaric entropy blob
    end
    set_level0_gas!(hier; D, vx = fill(v[1], N^3), vy = fill(v[2], N^3), vz = fill(v[3], N^3), e = E, sp1 = fill(sp[1], N^3), sp2 = fill(sp[2], N^3))
    hier.λ = Float32(λ)
    for _ in 1:nstep; advance_hierarchy!(hier); end
    Dn = level0_field(hier, :D) ./ ρ .- 1
    return maximum(Dn), sum(abs, Dn)
end

for BE in BACKENDS
@testset "Galilean: entropy blob, streaming vs rest frame [$BE]" begin
    pA, mA = _blob_run(BE, (0.1, 0.0, 0.0))      # streaming at Mach ~3 through the grid
    pB, mB = _blob_run(BE, (0.0, 0.0, 0.0))      # the same gas in its own rest frame
    @info "Galilean blob" peak_stream = pA peak_rest = pB
    @test pB > 0.9 * 0.5                          # at rest the isobaric blob is (nearly) exactly preserved
    @test pA < pB                                 # advection smears it
    @test (0.5 - pA) > 3 * (0.5 - pB)             # frame-shifted run: >= 3x less numerical diffusion of the peak
end

@testset "gas_uniform_kick! shift: velocities shift, mass and thermal energy conserved [$BE]" begin
    N = 16; ρ = 0.16; e = 1.0e-3; v0 = (0.03, -0.02, 0.01); vs = (0.03, -0.02, 0.01)
    hier = AMRHierarchy(; nbase = (N, N, N), B = 8, backend = BE, T = Float32, nsp = 2, gamma = 5/3, cfl = 0.3)
    init_base_level!(hier); build_level_tables!(hier, 0)
    sp = (CKb.encode_log2sp(1.0f-3), CKb.encode_log2sp(1.0f-9))
    D = ρ .* (1 .+ 0.1 .* sin.(2π .* (0:N^3-1) ./ N^3 .* 7)); 
    set_level0_gas!(hier; D, vx = fill(v0[1], N^3), vy = fill(v0[2], N^3), vz = fill(v0[3], N^3), e = fill(e, N^3), sp1 = fill(sp[1], N^3), sp2 = fill(sp[2], N^3))
    M0 = sum(level0_field(hier, :D)); G0 = sum(level0_field(hier, :Ge))
    BAb.gas_uniform_kick!(hier, .-vs)
    Dn = level0_field(hier, :D); S1 = level0_field(hier, :S1); S2 = level0_field(hier, :S2); S3 = level0_field(hier, :S3)
    @test maximum(abs.(S1 ./ Dn)) < 3e-6 && maximum(abs.(S2 ./ Dn)) < 3e-6 && maximum(abs.(S3 ./ Dn)) < 3e-6
    @test sum(Dn) ≈ M0 rtol = 1e-6
    @test sum(level0_field(hier, :Ge)) ≈ G0 rtol = 1e-6
end
end

@testset "baryon frame: stream relative to the window = stream - (p_d - p_f)/L; relative velocity v_b - v_c frame independent" begin
    L = 2.0; a = 0.01; gc = GasCosmo(; E = a -> 1.0, drift = (a1, a2) -> a2 - a1, kick = (a1, a2) -> a2 - a1, Ωb = 0.05, Ωc = 0.25, h = 0.7, box = L)
    vbc = (4.0, -1.0, -8.0)                                           # km/s, v ∝ 1/a
    pf = (1e-3, -2e-3, 3e-4)
    hz = (; spec = (; frame_state = a -> (0.5, (0.0, 0.0, 0.0), pf, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), frame_rel = nothing, q_c = zeros(3)), L = L)
    gs = (; gc, hz, vbc = a -> vbc)
    vs0 = BAb._stream_code(gs, a)
    @test collect(vs0) ≈ collect(gas_code_velocity(gc, a, vbc))                 # table frame: unchanged
    pbc = collect(gas_code_velocity(gc, a, vbc)) .* L                             # p_bc = L v~ = a v/100 (H0 = 1)
    @test pbc ≈ a .* collect(vbc) ./ 100
    BAb._DYNFRAME[hz] = BAb.DynFrame(:l1, zeros(3), collect(pf) .+ pbc, zeros(3), zeros(3))
    @test maximum(abs.(collect(BAb._stream_code(gs, a)))) < 1e-14                  # baryon frame: the buffer stream is gone
    # a gas carrying v_b = v_c + v_bc and CDM at v_c: window velocities (v - p_d/L) differ by v_bc in both frames
    vc = 0.01; vb = vc .+ collect(gas_code_velocity(gc, a, vbc))
    rel(pd) = (vb .- pd ./ L) .- (vc .- pd ./ L)
    @test rel(zeros(3)) ≈ rel(pbc) atol = 1e-15
    delete!(BAb._DYNFRAME, hz)
end

@testset "baryon frame: the lattice-hole image follows the expansion centre of a dynamic frame" begin
    L = 2.0; n = 5
    qp = (px = Float32.(0.5 .+ 0.1 .* (1:n)), py = Float32.(0.5 .+ 0.05 .* (1:n)), pz = fill(0.5f0, n))
    lat = BAb.LatticeHole(qp, nothing, zeros(Float32, 1), zeros(Float32, 1), zeros(Float32, 1), false)
    hz = (; L = L)
    @test BAb._lattice_parts(hz, lat, (L / 2, L / 2, L / 2)) === qp                    # table frame: the frozen lattice, no copy
    sc = BAb._lattice_parts(hz, lat, (L * 0.5 + 0.02, L * 0.5, L * 0.5 - 0.01))        # c_b displaced by (+0.02, 0, -0.01) h^-1 Mpc
    @test sc.px ≈ qp.px .+ Float32(0.02 / L) && sc.py == qp.py && sc.pz ≈ qp.pz .- Float32(0.01 / L)
end
