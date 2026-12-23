# test_checkpoint.jl — save/restore round-trip at a root boundary.
#   * every live block's fields/species/scales/φ restore BIT-exactly (by origin);
#   * continuation after restore is BIT-identical to the uninterrupted run
#     (pure-hydro path is deterministic; restored state ≡ original state).
const BA = BlockAMR

for BE in BACKENDS
@testset "checkpoint round-trip + bit-identical continuation [$BE]" begin
    σ = 2.0 / 128
    prof = sedov(σ, 1.0, 1e-5)
    mk() = (h = _ctu_center_refined(; backend = BE, nsp = 2, scheme = :ctu);
            set_ic!(h, 0, prof); set_ic!(h, 1, prof);
            c1 = BA.ChemistryKernels.encode_log2sp(1.0f-4);
            c2 = BA.ChemistryKernels.encode_log2sp(3.0f-6);
            _set_uniform_sp!(h, 0, c1, c2); _set_uniform_sp!(h, 1, c1, c2); h)
    ha = mk()                                    # reference: runs uninterrupted
    for _ in 1:4
        advance_hierarchy!(ha)
    end
    ckf = tempname() * ".jls"
    save_checkpoint(ckf, ha; extra = (mark = 42, v = [1.0, 2.0]))
    hb, ex = load_checkpoint(ckf; backend = BE)
    @test ex.mark == 42 && ex.v == [1.0, 2.0]
    @test hb.scheme === :ctu
    @test hb.nstep == ha.nstep
    # per-origin bit-exact restore of every field
    function bmap(h, l, f)
        lev = h.levels[l + 1]; hf = Array(getfield(lev, f))
        Dict(lev.meta[s].origin =>
             [hf[(Int(s)-1)*lev.stride + ((lev.ng+k-1)*lev.nd + (lev.ng+j-1))*lev.nd + (lev.ng+i-1) + 1]
              for i in 1:lev.B, j in 1:lev.B, k in 1:lev.B]
             for s in lev.live)
    end
    for l in 0:1, f in (:D, :S1, :S2, :S3, :Tau, :Ge, :phi)
        ma = bmap(ha, l, f); mb = bmap(hb, l, f)
        @test keys(ma) == keys(mb)
        @test all(ma[k] == mb[k] for k in keys(ma))
    end
    for l in 0:1
        @test Array(ha.levels[l+1].sp[1])[1] isa UInt16   # sanity
        sa = Set(zip([ha.levels[l+1].meta[s].origin for s in ha.levels[l+1].live]))
        @test length(sa) == length(ha.levels[l+1].live)
    end
    # continuation: both advance 3 more root steps → bit-identical state
    for _ in 1:3
        advance_hierarchy!(ha)
        advance_hierarchy!(hb)
    end
    for l in 0:1, f in (:D, :Tau, :Ge)
        ma = bmap(ha, l, f); mb = bmap(hb, l, f)
        @test all(ma[k] == mb[k] for k in keys(ma))
    end
    Ma = total_conserved(ha); Mb = total_conserved(hb)
    @test Ma[1] == Mb[1] && Ma[5] == Mb[5]
    rm(ckf; force = true)
end
end # for BE

# M15: chunked checkpoint file (header + one object per level + extra) reads back as the SAME state as the monolithic file
for BE in BACKENDS
@testset "chunked checkpoint file == monolithic [$BE]" begin
    prof = sedov(2.0 / 128, 1.0, 1e-5)
    h = _ctu_center_refined(; backend = BE, nsp = 2, scheme = :ctu); set_ic!(h, 0, prof); set_ic!(h, 1, prof)
    c1 = BA.ChemistryKernels.encode_log2sp(1.0f-4); c2 = BA.ChemistryKernels.encode_log2sp(3.0f-6)
    _set_uniform_sp!(h, 0, c1, c2); _set_uniform_sp!(h, 1, c1, c2)
    for _ in 1:2; advance_hierarchy!(h); end
    f1 = tempname() * ".jls"; f2 = tempname() * ".jls"
    withenv("BAM_CKPT_CHUNKED" => "0") do; save_checkpoint(f1, h; extra = (mark = 5, v = [3.0])); end
    withenv("BAM_CKPT_CHUNKED" => "1") do; save_checkpoint(f2, h; extra = (mark = 5, v = [3.0])); end
    a = BA._ckpt_read(f1); b = BA._ckpt_read(f2)
    @test keys(a) == keys(b) || Set(keys(a)) == Set(keys(b))
    @test a.extra == b.extra && a.nstep == b.nstep && length(a.levels) == length(b.levels)
    @test all(isequal(la, lb) for (la, lb) in zip(a.levels, b.levels))
    h2, ex = load_checkpoint(f2; backend = BE)
    @test ex.mark == 5 && h2.nstep == h.nstep
    rm(f1; force = true); rm(f2; force = true)
end
end # for BE (chunked)

# restore_checkpoint!: resume INTO an existing hierarchy that has only its base level (the two-fluid driver builds everything else normally, then resumes) ≡ continuous run, bit-identical
for BE in BACKENDS
@testset "restore_checkpoint! into a fresh base-level hierarchy [$BE]" begin
    σ = 2.0 / 128; prof = sedov(σ, 1.0, 1e-5)
    c1 = BA.ChemistryKernels.encode_log2sp(1.0f-4); c2 = BA.ChemistryKernels.encode_log2sp(3.0f-6)
    ha = _ctu_center_refined(; backend = BE, nsp = 2, scheme = :ctu); set_ic!(ha, 0, prof); set_ic!(ha, 1, prof); _set_uniform_sp!(ha, 0, c1, c2); _set_uniform_sp!(ha, 1, c1, c2)
    for _ in 1:4; advance_hierarchy!(ha); end
    ckf = tempname() * ".jls"; save_checkpoint(ckf, ha; extra = (mark = 7,))
    hb = AMRHierarchy(; nbase = (32, 32, 32), B = 16, backend = BE, T = Float32, nsp = 2, scheme = :ctu); init_base_level!(hb); build_level_tables!(hb, 0)
    @test restore_checkpoint!(hb, ckf).mark == 7
    @test length(hb.levels) == length(ha.levels) && hb.nstep == ha.nstep
    for _ in 1:3; advance_hierarchy!(ha); advance_hierarchy!(hb); end
    for l in 0:1, f in (:D, :S1, :Tau, :Ge)
        ma = Dict(ha.levels[l+1].meta[s].origin => Array(getfield(ha.levels[l+1], f))[(Int(s)-1)*ha.levels[l+1].stride+1:Int(s)*ha.levels[l+1].stride] for s in ha.levels[l+1].live)
        mb = Dict(hb.levels[l+1].meta[s].origin => Array(getfield(hb.levels[l+1], f))[(Int(s)-1)*hb.levels[l+1].stride+1:Int(s)*hb.levels[l+1].stride] for s in hb.levels[l+1].live)
        @test keys(ma) == keys(mb) && all(ma[k] == mb[k] for k in keys(ma))
    end
    hc = _ctu_center_refined(; backend = BE, nsp = 2, scheme = :ctu)
    @test_throws ErrorException restore_checkpoint!(hc, ckf)                     # refined levels already present
    rm(ckf; force = true)
end
end # for BE

# M21 S2: a gravity-only (DMO) hierarchy holds no gas pools: its checkpoint must not read them (the ghost-zone gather read past the empty arrays: the BlockAMR precompile
# workload died with a BoundsError in `_ckpt_level` on its gravity-only fixture, on every precompile since the BAM_CKPT_GHOSTS commit d20fb0ca).
for BE in BACKENDS
@testset "checkpoint of a gravity-only hierarchy does not touch the (absent) gas pools [$BE]" begin
    h = AMRHierarchy(; nbase = (16, 16, 16), B = 8, ng = 2, backend = BE, T = Float32, nsp = 0, gamma = 5 / 3, cfl = 0.3, Lcap = 1, scheme = :ctu, gravity_only = true)
    init_base_level!(h); build_level_tables!(h, 0)
    for ghosts in ("1", "0")
        withenv("BAM_CKPT_GHOSTS" => ghosts) do
            ck = BA.checkpoint_state(h; extra = (mark = 1,))
            @test length(ck.levels) == 1 && length(ck.levels[1].origins) == length(h.levels[1].live)
            @test ck.levels[1].full === nothing && ck.extra.mark == 1
            f = tempname() * ".jls"
            withenv("BAM_CKPT_CHUNKED" => "1") do; save_checkpoint(f, h; extra = (mark = 2,)); end
            @test BA._ckpt_read(f).extra.mark == 2
            rm(f; force = true)
        end
    end
end
end
