# test_gas_outer.jl — outer gas that follows the table's LPT shell (zoom_gas.jl "outer gas that follows the table's LPT field").
# Synthetic shell: a regular lattice of elements (spacing = the topgrid cell) with a first-order displacement field psi(q); the gas outside r_reset must take
# rho_g = f_b (1 + delta_LPT), v = stream + shell velocity; a uniform mode must leave rho_g = f_b and give a uniform velocity.
import ChemistryKernels
const CKo = ChemistryKernels
const BAo = BlockAMR

mutable struct _FakeHZ; spec::Any; N::Int; L::Float64; xcq::Vector{Float64}; Wq::Vector{Float64}; end

function _lpt_shell(be, N, L; psi_fun, nlat = 48)       # lattice spacing h/2: CIC of a lattice with spacing = cell is resonant (O(psi') sawtooth)
    h = L / N / 2; qs = Float32[]; ps = Float32[]
    cs = ((0:nlat-1) .- (nlat - 1) / 2) .* h                          # lattice offsets rel. to the target (box centre)
    q = Float32[cs[i] for i in 1:nlat, j in 1:nlat, k in 1:nlat]; qy = Float32[cs[j] for i in 1:nlat, j in 1:nlat, k in 1:nlat]; qz = Float32[cs[k] for i in 1:nlat, j in 1:nlat, k in 1:nlat]
    nS = nlat^3; qrel = Float32.(vcat(vec(q)', vec(qy)', vec(qz)'))
    psi = zeros(Float32, 3, nS, 1); for j in 1:nS; psi[:, j, 1] .= psi_fun(Float64.(qrel[:, j])); end
    dv(x) = BAo.to_device(be, x, Float32)
    return BAo.ShellData(dv(qrel), dv(psi), dv(fill(Float32(h^3), nS)), nS, 1, nothing)
end

for BE in BACKENDS
@testset "outer gas follows the LPT shell [$BE]" begin
    be = BAo.backend(BE); N = 32; L = 1.0; h = L / N; fb = 0.16; Dg = 0.5; pwv = 0.3
    k = 2π * 2 / L; A = 0.02 / (Dg * k)               # delta amplitude 0.02 at D = 0.5
    ΩE = (; Ωm = 0.3)
    function setup(psi_fun)
        sh = _lpt_shell(be, N, L; psi_fun)
        spec = BAo.ZoomSpec(; Ωm = 0.3, L, frame_state = a -> (Dg, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), alm_at = D -> zeros(1),
                            kick_factor = (a1, a2) -> a2 - a1, drift_factor = (a1, a2) -> a2 - a1, ext = nothing, hole = nothing, shell = sh,
                            shell_pw = a -> (pwv, 0.0, 0.0, 0.0))
        hz = _FakeHZ(spec, N, L, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        hier = AMRHierarchy(; nbase = (N, N, N), B = 8, backend = BE, T = Float32, nsp = 3, gamma = 5/3, cfl = 0.3)
        init_base_level!(hier); build_level_tables!(hier, 0)
        gc = GasCosmo(; E = a -> 1.0, drift = (a1, a2) -> a2 - a1, kick = (a1, a2) -> a2 - a1, Ωb = 0.05, Ωc = 0.25, h = 0.7, box = L)
        gs = GasZoom(; gc, hier, hz, outside = GasOutside(fb, 1.0e-3, 1.0e-3, 1.0e-9, 0.5, 1.0e-14), vbc = a -> (0.0, 0.0, 0.0), vtarget = a -> (0.0, 0.0, 0.0), a0 = 0.5, drag = false, chem = nothing)
        return gs, hz, hier
    end
    interior = [(i, j, kk) for i in 12:21, j in 12:21, kk in 12:21]                   # well inside the lattice (cells 4..27), away from its edge
    idx(i, j, kk) = i + N * (j - 1 + N * (kk - 1))
    # (a) linear mode: delta = -D A k cos(k x), v = pw A sin(k x)/L (code units)
    gs, hz, hier = setup(q -> (A * sin(k * (q[1] + L / 2)), 0.0, 0.0))                  # box x = q + L/2 (cb = 0 -> offset 0; lattice centred on 0 -> + L/2 through `off` below)
    hz.xcq .= 0.0; hz.Wq .= -L / 2                                                    # cb = (xcq - Wq)/L = 1/2 -> box coordinate = q + L/2
    set_gas_bc!(gs.hier; rho = fb, v = (0.0, 0.0, 0.0), e = 1.0e-3, sp = (CKo.encode_log2sp(1.0f-3), CKo.encode_log2sp(1.0f-9), CKo.encode_log2sp(1.0f-14)))
    set_gas_outer_lpt!(gs, fb)
    st = BAo.gas_outer_lpt_fields!(gs, 0.5)
    Dt = Float64.(BAo.to_host(st.Dt)); S1 = Float64.(BAo.to_host(st.S1)); S2 = Float64.(BAo.to_host(st.S2))
    xc(i) = (i - 0.5) * h
    errD = maximum(abs(Dt[idx(i, j, kk)] / fb - 1 + Dg * A * k * cos(k * xc(i))) for (i, j, kk) in interior)
    errv = maximum(abs(S1[idx(i, j, kk)] / Dt[idx(i, j, kk)] - pwv * A * sin(k * xc(i)) / L) for (i, j, kk) in interior)
    @test errD < 0.15 * 0.02                              # CIC/lattice error << the 2 % contrast
    @test errv < 0.1 * pwv * A / L
    @test maximum(abs.(S2[idx(i, j, kk)] for (i, j, kk) in interior)) < 1e-6 * fb         # no transverse flow
    # outside the lattice: uniform state (rho_sh = rho_0 = 0)
    @test isapprox(Dt[idx(1, 1, 1)], fb; rtol = 1e-6) && S1[idx(1, 1, 1)] == 0
    # gas_reset_field! writes the target beyond rfrac and leaves the inside alone
    set_level0_gas!(hier; D = fill(2fb, N^3), vx = zeros(N^3), vy = zeros(N^3), vz = zeros(N^3), e = fill(1.0e-3, N^3),
                    sp1 = fill(CKo.encode_log2sp(1.0f-3), N^3), sp2 = fill(CKo.encode_log2sp(1.0f-9), N^3), sp3 = fill(CKo.encode_log2sp(1.0f-14), N^3))
    BAo.gas_reset_field!(hier, 0.25, st.Dt, st.S1, st.S2, st.S3)
    D0 = level0_field(hier, :D); S10 = level0_field(hier, :S1)
    rr(i, j, kk) = sqrt(((i - 0.5) / N - 0.5)^2 + ((j - 0.5) / N - 0.5)^2 + ((kk - 0.5) / N - 0.5)^2)
    ins = (16, 16, 16); out = (3, 16, 16)
    @test rr(ins...) < 0.25 && rr(out...) > 0.25
    @test D0[idx(ins...)] ≈ 2fb rtol = 1e-6
    @test D0[idx(out...)] ≈ Dt[idx(out...)] rtol = 1e-5
    @test S10[idx(out...)] ≈ S1[idx(out...)] rtol = 1e-4 atol = 1e-9
    # (b) uniform mode: psi = const -> rho = f_b, uniform velocity
    gs, hz, hier = setup(q -> (2.0e-3, -1.0e-3, 0.0)); hz.Wq .= -L / 2
    set_gas_bc!(gs.hier; rho = fb, v = (0.0, 0.0, 0.0), e = 1.0e-3, sp = (CKo.encode_log2sp(1.0f-3), CKo.encode_log2sp(1.0f-9), CKo.encode_log2sp(1.0f-14)))
    set_gas_outer_lpt!(gs, fb)
    st = BAo.gas_outer_lpt_fields!(gs, 0.5)
    Dt = Float64.(BAo.to_host(st.Dt)); S1 = Float64.(BAo.to_host(st.S1)); S2 = Float64.(BAo.to_host(st.S2))
    @test maximum(abs(Dt[idx(i, j, kk)] / fb - 1) for (i, j, kk) in interior) < 1e-4
    @test all(abs(S1[idx(i, j, kk)] / Dt[idx(i, j, kk)] - pwv * 2.0e-3 / L) < 1e-5 for (i, j, kk) in interior)
    @test all(abs(S2[idx(i, j, kk)] / Dt[idx(i, j, kk)] + pwv * 1.0e-3 / L) < 1e-5 for (i, j, kk) in interior)
end
end
