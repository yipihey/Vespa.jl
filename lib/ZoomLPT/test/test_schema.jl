using Test, Random, HDF5
import ZoomLPT
const ZL = ZoomLPT

function _make_table(; with_inside=true, seed=1, nhigher=1)
    rng = MersenneTwister(seed)
    Nt = 12; lmax = 6; n = 50
    sh(n) = ZL.ShellData(randn(rng, 3, n), rand(rng, n), randn(rng, 3, n), randn(rng, 3, n),
                         [randn(rng, 3, n) for _ in 1:nhigher])
    ZL.ZoomTable(;
        cosmology=Dict{String,Any}("Omega_m" => 0.3111, "Omega_b" => 0.0490, "Omega_L" => 0.6889, "H0" => 67.66,
                                   "sigma_8" => 0.8102, "n_s" => 0.9665, "w_0" => -1.0, "w_a" => 0.0, "m_nu" => 0.06),
        provenance=Dict{String,Any}("panphasia_descriptor" => "[Panph1,L16,(31250,23438,31250),S3,CH-999,zoom-test]",
                                    "music2_build" => "test-build", "music2_config_inside" => "[setup]\nboxlength=100\n",
                                    "music2_config_outside" => "[setup]\nboxlength=100\n# filter\n", "zoomlpt_git" => "abc1234"),
        q_c=[50.0, 51.0, 52.0], R_N=8.0, R_S=12.0, criterion=Dict{String,Any}("tau" => 0.6, "buffer" => 10.0),
        filter_kind="supergauss", filter_n=4.0, filter_kc=2.5,
        lpt_order=2, level_offsets=[0, 100], level_sizes=[100, 50], level_dx=[1.0, 0.5],
        D=sort(rand(rng, Nt)) .* 0.99 .+ 0.01, lna=randn(rng, Nt), interp="chebyshev", time_var="D",
        domain=[0.01, 1.0],
        x_c=randn(rng, 3, Nt), dx_c_dD=randn(rng, 3, Nt), frame_accel=randn(rng, 3, Nt),
        alm=randn(rng, (lmax + 1)^2, Nt), l_max=lmax, R_valid=rand(rng, Nt),
        shell=sh(n), inside_lpt=with_inside ? sh(30) : nothing, created="2026-11-10T00:00:00Z")
end

function _tables_equal(a::ZL.ZoomTable, b::ZL.ZoomTable)
    for f in fieldnames(ZL.ZoomTable)
        x = getfield(a, f); y = getfield(b, f)
        if x isa ZL.ShellData
            _shell_eq(x, y) || return false
        elseif x === nothing || y === nothing
            x === y || return false
        elseif x isa AbstractDict
            keys(x) == keys(y) && all(k -> isequal(x[k], y[k]), keys(x)) || return false
        else
            isequal(x, y) || return false
        end
    end
    return true
end
_shell_eq(x::ZL.ShellData, y::ZL.ShellData) = x.q == y.q && x.V == y.V && x.psi1 == y.psi1 && x.psi2 == y.psi2 &&
    length(x.psi_higher) == length(y.psi_higher) && all(x.psi_higher .== y.psi_higher)

@testset "schema zoomlpt-table/1" begin
    dir = mktempdir()
    @testset "round trip is bit-identical (with and without /inside_lpt)" begin
        for wi in (true, false)
            t = _make_table(; with_inside=wi)
            p = joinpath(dir, "rt_$wi.h5")
            ZL.write_table(p, t)
            t2 = ZL.read_table(p)
            @test _tables_equal(t, t2)
            @test (t2.inside_lpt === nothing) == !wi
            # rewriting the read table reproduces the same checksum
            p2 = joinpath(dir, "rt2_$wi.h5"); ZL.write_table(p2, t2)
            c1 = h5open(f -> read(HDF5.attributes(f)["checksum"]), p); c2 = h5open(f -> read(HDF5.attributes(f)["checksum"]), p2)
            @test c1 == c2 && length(c1) == 64
        end
    end

    @testset "layout and unit strings follow the ADR" begin
        p = joinpath(dir, "layout.h5"); ZL.write_table(p, _make_table())
        h5open(p, "r") do f
            @test read(HDF5.attributes(f)["schema"]) == "zoomlpt-table/1"
            for g in ("units", "cosmology", "provenance", "region", "filter", "lpt", "time", "frame", "far", "shell", "inside_lpt")
                @test haskey(f, g)
            end
            u = HDF5.attributes(f["units"])
            @test read(u["length"]) == "comoving Mpc/h"
            @test read(u["potential"]) == "reduced: lap(Phi)=delta"
            @test read(u["time"]) == "D (D(a=1)=1)"
            @test size(f["far"]["alm"]) == (49, 12)
            @test size(f["shell"]["psi1"]) == (3, 50)
            @test haskey(f["shell"], "psi3")
        end
    end

    @testset "tampering is detected" begin
        p = joinpath(dir, "tamper.h5"); ZL.write_table(p, _make_table())
        h5open(p, "r+") do f
            d = f["far"]["alm"]; v = read(d); v[3, 4] += 1e-9; write(d, v)
        end
        err = try; ZL.read_table(p); nothing; catch e; e; end
        @test err !== nothing && occursin("checksum mismatch", sprint(showerror, err))
        @test ZL.read_table(p; verify=false) isa ZL.ZoomTable           # explicit opt-out still reads
        # attribute tampering (provenance) is detected too
        p2 = joinpath(dir, "tamper2.h5"); ZL.write_table(p2, _make_table())
        h5open(p2, "r+") do f
            HDF5.delete_attribute(f["provenance"], "zoomlpt_git"); HDF5.attributes(f["provenance"])["zoomlpt_git"] = "evil"
        end
        @test_throws ErrorException ZL.read_table(p2)
        # single shell value
        p3 = joinpath(dir, "tamper3.h5"); ZL.write_table(p3, _make_table())
        h5open(p3, "r+") do f
            d = f["shell"]["V"]; v = read(d); v[1] = 0.0; write(d, v)
        end
        @test_throws ErrorException ZL.read_table(p3)
    end

    @testset "order-2 tables (no psi_higher) validate and round-trip" begin
        t2 = _make_table(; nhigher=0)
        @test isempty(t2.shell.psi_higher)
        p2 = tempname() * ".h5"
        ZL.write_table(p2, t2)
        r2 = ZL.read_table(p2; verify=true)
        @test _tables_equal(t2, r2)
        rm(p2; force=true)
    end

    @testset "schema version mismatch errors clearly" begin
        p = joinpath(dir, "ver.h5"); ZL.write_table(p, _make_table())
        h5open(p, "r+") do f
            HDF5.delete_attribute(f, "schema"); HDF5.attributes(f)["schema"] = "zoomlpt-table/2"
        end
        err = try; ZL.read_table(p); nothing; catch e; e; end
        msg = err === nothing ? "" : sprint(showerror, err)
        @test occursin("schema version mismatch", msg) && occursin("zoomlpt-table/2", msg) && occursin("zoomlpt-table/1", msg)
    end

    @testset "optional/empty fields (no levels, no criterion, no domain)" begin
        t = _make_table(; with_inside=false)
        t0 = ZL.ZoomTable(; (f => getfield(t, f) for f in fieldnames(ZL.ZoomTable))...,
                          level_offsets=Int[], level_sizes=Int[], level_dx=Float64[], domain=Float64[],
                          criterion=Dict{String,Any}())
        p = joinpath(dir, "empty.h5"); ZL.write_table(p, t0)
        t1 = ZL.read_table(p)
        @test isempty(t1.level_offsets) && isempty(t1.criterion) && t1.domain == [minimum(t0.D), maximum(t0.D)]
        @test t1.alm == t0.alm
    end

    @testset "validation of inconsistent tables" begin
        t = _make_table()
        bad = ZL.ZoomTable(; (f => getfield(t, f) for f in fieldnames(ZL.ZoomTable))..., alm=zeros(10, 12))
        @test_throws ErrorException ZL.write_table(joinpath(dir, "bad.h5"), bad)
    end
end
