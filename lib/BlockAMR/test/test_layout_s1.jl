# test_layout_s1.jl — layout (a) stage S1: streamed levels on a SEGMENTED host layout (BAM_STREAM_SEG=1) ≡ resident, bitwise.
# Needs the definitions of test_stream.jl / test_stream_parent.jl (`_st_run`, `_sp_regrid_run`) and test_layout_s0.jl (`ls_report`, `LS_ENVS`).
# The layout is perturbed by `BA._TEST_SEG` BEFORE any data is placed: random local slot permutation inside every chunk, extra holes (up to the
# segment capacity), shuffled free lists; the host pools' holes are NaN-poisoned (`ls_seg_poison`) so a kernel that reads a hole fails loudly.
using Random
const BA = BlockAMR

# shuffle local slots of every chunk of a freshly built layout: live blocks (key order) -> random distinct local slots in 1:hw, hw = n + holes
function ls_seg_scatter!(L::BA.SegLayout, seed::Integer; holes::Real = 0.4)
    rng = Xoshiro(seed)
    for c in L.chunks
        n = length(c.live); n == 0 && continue
        hw = min(L.cap, n + max(1, round(Int, holes * n)))
        slots = randperm(rng, hw)
        c.live = Int32.(slots[1:n]); c.free = Int32.(slots[n+1:end]); c.hw = Int32(hw)
    end
    BA.seg_check(L)
    return nothing
end

function ls_withseg(f, seed; cap = 8, fill = 0.6, holes = 0.4, scatter = true)
    BA.SEG_ON[] = true
    try
        withenv("BAM_SEG_CAP" => string(cap), "BAM_SEG_FILL" => string(fill)) do
            BA._TEST_SEG[] = scatter ? (L -> ls_seg_scatter!(L, seed; holes)) : nothing
            try
                return f()
            finally
                BA._TEST_SEG[] = nothing
            end
        end
    finally
        BA.SEG_ON[] = nothing
    end
end

function ls_testsets_S1(BE; envs = LS_ENVS)
    ch = (a_value = 1 / 21, density_units = 1e-24, length_units = 3.0e21, time_units = 3.0e15, mode = :analytic_u16)
    for (en, env) in pairs(envs)
        withenv(env...) do
            @testset "S1[$en] seg: hydro ctu/rk2 (no gravity)" begin
                for scheme in (:ctu, :rk2)
                    ref, _ = _st_run(BE, :device; grav = false, scheme)
                    for (seed, sc) in ((1, true), (2, false))
                        str, _ = ls_withseg(seed; scatter = sc) do; _st_run(BE, :stream; grav = false, scheme); end
                        @test ls_report("S1[$en] hydro $scheme seed$seed scatter=$sc", ref, str)
                    end
                end
            end
            @testset "S1[$en] seg: gas + gravity MG (CG on/off), reflux, subcycle, levels [2] / [1,2]" begin
                for kry in ("0", "1"), levels in ([2], [1, 2])
                    withenv("BAM_BSMG_KRYLOV" => kry) do
                        ref, _ = _st_run(BE, :device; parts = false)
                        for seed in (3, 4)
                            str, _ = ls_withseg(seed) do; _st_run(BE, :stream; parts = false, levels, debug = true); end
                            @test ls_report("S1[$en] grav krylov=$kry levels=$levels seed$seed", ref, str)
                        end
                    end
                end
            end
            @testset "S1[$en] seg: RK2 gas + gravity, levels [1,2]" begin
                ref, _ = _st_run(BE, :device; parts = false, scheme = :rk2)
                str, _ = ls_withseg(5) do; _st_run(BE, :stream; parts = false, scheme = :rk2, levels = [1, 2]); end
                @test ls_report("S1[$en] rk2 grav", ref, str)
            end
            @testset "S1[$en] seg: DM deposit (DEPINT) + gather + kick" begin
                withenv("BAM_DEPINT" => "1") do
                    ref, _ = _st_run(BE, :device)
                    for seed in (6, 7)
                        str, _ = ls_withseg(seed) do; _st_run(BE, :stream); end
                        @test ls_report("S1[$en] DEPINT seed$seed", ref, str)
                    end
                end
            end
            @testset "S1[$en] seg: chemistry nsp=2" begin
                withenv("BAM_TCMB_FLOOR" => "0") do
                    ref, _ = _st_run(BE, :device; nsp = 2, chem = ch, parts = false)
                    str, _ = ls_withseg(8) do; _st_run(BE, :stream; nsp = 2, chem = ch, parts = false, levels = [1, 2]); end
                    @test ls_report("S1[$en] chem", ref, str)
                end
            end
        end
    end
end

# ── regrid chains: the segmented layout survives regrids (alloc / free / split / merge / compaction, news prolonged in place) ───────────────
function ls_testsets_S1_regrid(BE; envs = LS_ENVS)
    for (en, env) in pairs(envs)
        withenv(env...) do
            @testset "S1[$en] seg: regrid chain with sigma-delta species (nsp=2): news / moves / recycled holes carry spr like resident" begin
                hk = (; s1 = 32, s2 = 32, s3 = 32, nsp = 2)
                for scheme in (:ctu, :rk2)
                    ref = _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 5)
                    @test any(k -> k isa Tuple && k[2] === :spr1 && any(v -> any(!=(0f0), v), values(ref[k])), keys(ref))     # the residuals are exercised
                    for (seed, levels, cap, fill, mig) in ((31, [1, 2, 3], 8, 0.6, "0"), (32, [1, 2], 6, 0.9, "0"), (33, [1, 2, 3], 8, 0.6, "1"))
                        withenv("BAM_SEG_FORCE_MIGRATE" => mig) do
                            str = ls_withseg(seed; cap, fill) do; _sp_regrid_run(BE, :stream; levels, scheme, hk, lmax = 3, nroot = 5, debug = true); end
                            @test ls_report("S1[$en] spr chain $scheme levels=$levels cap=$cap fill=$fill migrate=$mig", ref, str; skipO = true)
                        end
                    end
                end
            end
            @testset "S1[$en] seg: 4-level regrid chain (alloc/free/split/merge, in-place pools)" begin
                hk = (; s1 = 32, s2 = 32, s3 = 32)
                for scheme in (:ctu, :rk2)
                    ref = _sp_regrid_run(BE, :device; scheme, hk, lmax = 3, nroot = 4)
                    for (seed, levels, cap, fill, mig) in ((21, [1, 2, 3], 8, 0.6, "0"), (22, [1, 2], 6, 0.9, "0"), (23, [1, 2, 3], 8, 0.6, "1"))
                        withenv("BAM_SEG_FORCE_MIGRATE" => mig) do
                            str = ls_withseg(seed; cap, fill) do; _sp_regrid_run(BE, :stream; levels, scheme, hk, lmax = 3, nroot = 4, debug = true); end
                            @test ls_report("S1[$en] chain $scheme levels=$levels cap=$cap fill=$fill migrate=$mig", ref, str; skipO = true)
                        end
                    end
                end
            end
        end
    end
end
