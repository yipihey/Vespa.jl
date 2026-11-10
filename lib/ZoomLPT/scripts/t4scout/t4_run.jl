# WP-F: GPU PM run (DiscoDJNative, BullFrog, Float32, lean solver) from 2LPT ICs on the MUSIC2 PANPHASIA delta.
# usage: JULIA_CUDA_HARD_MEMORY_LIMIT=20GiB julia --project=. t4_run.jl <icname> <outname> <res_pm> <n_steps> [zstart=200] [order=2]
# Writes Psi (unwrapped displacement q->x, Float32, [x,y,z,comp]) snapshots at z = 40,30,25,20.
using CUDA, DiscoDJNative, HDF5, FFTW, Printf, ZoomLPT, Dates
const DJ = DiscoDJNative
FFTW.set_num_threads(1)
const SCRATCH = "/zpool/nvme/data/tabel_scratch/zoomlpt/wpF"
icname, outname = ARGS[1], ARGS[2]
res_pm, n_steps = parse(Int, ARGS[3]), parse(Int, ARGS[4])
zstart = length(ARGS) >= 5 ? parse(Float64, ARGS[5]) : 200.0
order = length(ARGS) >= 6 ? parse(Int, ARGS[6]) : 2
L = 2.0
const ZSNAP = [40.0, 30.0, 25.0, 20.0]

c = Cosmology("Planck18EEBAOSN")
a_of_z(z) = 1 / (1 + z)
logf = joinpath(SCRATCH, icname, "music.conf_log.txt")
DM = music_dplus_start(logf)
m = read_music_generic(joinpath(SCRATCH, icname, "ic.hdf5"); boxlength=L, fields=[:delta])
rho = music_level(m, m.levelmin).fields[:delta]
N = size(rho, 1)
zic = parse(Float64, match(r"zstart\s*=\s*([0-9.]+)", read(joinpath(SCRATCH, icname, "music.conf"), String))[1])
println("N=$N res_pm=$res_pm n_steps=$n_steps zstart=$zstart order=$order  MUSIC zic=$zic D_M(zic)=$DM rms(delta_zic)=$(sqrt(sum(abs2, rho)/length(rho)))")
# linear delta normalised so that DiscoDJ's D(a(zic)) * delta0 == MUSIC's rho at zic
Dic = DJ._Dplus(c, a_of_z(zic))
println("DiscoDJ D(zic)=$Dic  (MUSIC, radiation-aware: $DM)  ratio=$(Dic/DM)")
delta0 = rho ./ Dic
# phi_hat = rfft(delta,[3,1,2]) * (-1/k^2)
fh = rfft(delta0, [3, 1, 2])
kf(n) = [(i <= n ÷ 2 ? i : i - n) * 2π / L for i in 0:n-1]
kx = kf(N); kz = [i * 2π / L for i in 0:N÷2]
for i in axes(fh, 1), j in axes(fh, 2), l in axes(fh, 3)
    k2 = kx[i]^2 + kx[j]^2 + kz[l]^2
    fh[i, j, l] = k2 == 0 ? 0 : -fh[i, j, l] / k2
end
fphi = CuArray(ComplexF32.(fh)); fh = nothing; delta0 = nothing; rho = nothing
K = to_gpu(nlpt_kernels(N, L; T=Float32, ext=parse(Int, get(ENV, "ICEXT", string(5N ÷ 4)))))
t_ic = @elapsed begin
    sh = compute_core(fphi, K; n_order=order, mode=Symbol(get(ENV, "ICMODE", "fast")))
    Ψ0, Π0 = nbody_ics_lpt(c, sh, a_of_z(zstart); n_order=order)
end
sh = nothing; fphi = nothing; K = nothing; GC.gc(true); CUDA.reclaim()
@printf "ICs on GPU %.1f s, rms|psi0|=%.4g, GPU used %.1f GiB\n" t_ic sqrt(sum(abs2, Ψ0)/N^3) (CUDA.total_memory()-CUDA.free_memory())/2^30

# time grid: uniform in D from zstart, snapshot epochs are nodes
Dg(z) = DJ._Dplus(c, a_of_z(z))
D0, D1 = Dg(zstart), Dg(ZSNAP[end])
g = collect(range(D0, D1, length=n_steps + 1))
for z in ZSNAP; i = argmin(abs.(g .- Dg(z))); g[i] = Dg(z); end
g = sort(unique(g)); g[1] = D0; g[end] = D1
agrid = a_of_Dplus.(Ref(c), g); agrid[1] = a_of_z(zstart); agrid[end] = a_of_z(ZSNAP[end])
snapmap = Dict(round(a_of_z(z), digits=10) => z for z in ZSNAP)
q1 = Float32[(i - 1) * (L / N) for i in 1:N]
qd = (CuArray(reshape(q1, N, 1, 1)), CuArray(reshape(q1, 1, N, 1)), CuArray(reshape(q1, 1, 1, N)))
peak = Ref(0.0); tsnap = Ref(0.0)
mkpath(joinpath(SCRATCH, outname))
function snapshot(Psi, a, k)
    z = get(snapmap, round(a, digits=10), nothing); z === nothing && return
    t = @elapsed h5open(joinpath(SCRATCH, outname, @sprintf("snap_z%02d.h5", round(Int, z))), "w") do f
        f["Psi"] = Array(Psi); attrs(f)["z"] = z; attrs(f)["a"] = a; attrs(f)["L"] = L; attrs(f)["N"] = N
    end
    tsnap[] += t
    @printf "  snapshot z=%g at step %d  (write %.1f s)\n" z k t
    flush(stdout)
end
nvml_used() = parse(Int, strip(read(`nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`, String)))
# own KDK loop = run_nbody(stepper=:bullfrog, lean=true) with Psi/Mom updated in place and no input copies (memory)
co = stepper_coefficients(c, :bullfrog, agrid[1], agrid[end], length(agrid) - 1; time_var=agrid)
cfg = PMConfig(res_pm=res_pm, n_part=N, boxsize=L, worder=2, grad_order=4)
solver = PMSolverLean(cfg, Ψ0)
Psi = Ψ0; Mom = Π0            # bullfrog: momentum variable is Pi = dPsi/dD
CUDA.reclaim()
println("setup done, GPU used ", round((CUDA.total_memory() - CUDA.free_memory()) / 2^30, digits=1), " GiB; nvml ", nvml_used(), " MiB"); flush(stdout)
T = Float32
t = @elapsed for k in 1:length(agrid)-1
    Psi .+= T(co.ddrift1[k]) .* Mom
    Mom .= T(co.alpha[k]) .* Mom .+ T(co.beta[k]) .* pm_acceleration!(solver, Psi)
    Psi .+= T(co.ddrift2[k]) .* Mom
    if k % 10 == 0
        peak[] = max(peak[], nvml_used() / 1024)
        @printf "  step %d/%d a=%.5f z=%.2f  rms|Psi|=%.4g\n" k length(agrid)-1 co.all_a[k+1] 1/co.all_a[k+1]-1 sqrt(sum(abs2, Psi) / N^3); flush(stdout)
    end
    snapshot(Psi, co.all_a[k+1], k)
end
@printf "RUN DONE: %d steps, wall %.1f s total (%.1f s snapshot I/O), PM %.2f s/step, peak nvml %.1f GiB, %s\n" length(agrid)-1 t tsnap[] (t-tsnap[])/(length(agrid)-1) peak[] string(now())
