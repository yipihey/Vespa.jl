# abn02_proj.jl <snap.jls> <out.h5> -- ABN02-style density-weighted projections of a run_gas.jl leaf-cell snapshot about the densest cell.
# Panels: widths (pc PROPER, env ABN_WIDTHS, default 3000,300,30,3,0.3,0.03), slab depth = panel width, along z.  Each leaf cell is deposited with exact
# area overlap on the pixels it covers, weight = gas mass in the slab (rho*dx^3 * depth fraction); images are mass-weighted means <n_H>_m = int rho^2/int rho,
# <T>_m, <x_H2>_m; also the column density N_H and depth-coverage fraction (cells exist only within the dump region).  Threaded over cells.  CPU only.
using Serialization, HDF5, Printf
snap = deserialize(ARGS[1]); outh5 = ARGS[2]
L = snap.L; h = snap.h; z = snap.z; pcbox = L * 1e6 / h / (1 + z)
widths = parse.(Float64, split(get(ENV, "ABN_WIDTHS", "3000,300,30,3,0.3,0.03"), ","))
npx = parse(Int, get(ENV, "ABN_NPX", "800")); P = length(widths)
w1(d) = d - round(d)
cells = snap.cells
ipk_l = 0; ipk_n = 0; rmax = -Inf
for (li, c) in enumerate(cells); m, n = findmax(c.rho); if m > rmax; global rmax = m; global ipk_l = li; global ipk_n = n; end; end
c0 = (cells[ipk_l].X[ipk_n], cells[ipk_l].Y[ipk_n], cells[ipk_l].Z[ipk_n])
@printf("z=%.5f nHmax=%.4e densest cell level %d dx=%.4e pc centre %s ; threads %d ; total cells %d\n", z, snap.nHm * rmax, cells[ipk_l].l, cells[ipk_l].dx * pcbox, c0, Threads.nthreads(), sum(length(c.X) for c in cells))
println("T=", cells[ipk_l].T[ipk_n], " xH2=", cells[ipk_l].xH2[ipk_n]); flush(stdout)
nt = Threads.maxthreadid()
acc = [zeros(npx, npx, P, 5) for _ in 1:nt]      # mass, m*nH, m*T, m*xH2, covered depth (box units)
wb = widths ./ pcbox; pw = wb ./ npx
for c in cells
    dx = c.dx; hd = dx / 2; nc = length(c.X)
    # panels this level can contribute to; skip cheaply
    Threads.@threads :static for n in 1:nc
        tid = Threads.threadid(); A = acc[tid]
        ddx = w1(c.X[n] - c0[1]); ddy = w1(c.Y[n] - c0[2]); ddz = w1(c.Z[n] - c0[3])
        mrho = c.rho[n]; gm = snap.fb * mrho * dx^3; nHn = snap.nHm * mrho; Tn = Float64(c.T[n]); h2 = Float64(c.xH2[n])
        for p in 1:P
            hw = wb[p] / 2
            (abs(ddx) >= hw + hd || abs(ddy) >= hw + hd || abs(ddz) >= hw + hd) && continue
            zo = min(ddz + hd, hw) - max(ddz - hd, -hw); zo <= 0 && continue
            mm = gm * zo / dx
            x0 = ddx - hd; x1 = ddx + hd; y0 = ddy - hd; y1 = ddy + hd
            j0 = max(1, floor(Int, (x0 + hw) / pw[p]) + 1); j1 = min(npx, floor(Int, (x1 + hw) / pw[p]) + 1)
            i0 = max(1, floor(Int, (y0 + hw) / pw[p]) + 1); i1 = min(npx, floor(Int, (y1 + hw) / pw[p]) + 1)
            for i in i0:i1
                yl = -hw + (i - 1) * pw[p]; fy = (min(y1, yl + pw[p]) - max(y0, yl)) / dx; fy <= 0 && continue
                for j in j0:j1
                    xl = -hw + (j - 1) * pw[p]; fx = (min(x1, xl + pw[p]) - max(x0, xl)) / dx; fx <= 0 && continue
                    m2 = mm * fx * fy
                    A[i, j, p, 1] += m2; A[i, j, p, 2] += m2 * nHn; A[i, j, p, 3] += m2 * Tn; A[i, j, p, 4] += m2 * h2
                    A[i, j, p, 5] += zo * fx * fy * dx^2 / pw[p]^2     # depth x (covered area fraction of the pixel)
                end
            end
        end
    end
end
S = sum(acc)
h5open(outh5, "w") do f
    for p in 1:P
        m = S[:, :, p, 1]; g = "p$(p)"
        f["$g/nH"] = Float32.(S[:, :, p, 2] ./ m); f["$g/T"] = Float32.(S[:, :, p, 3] ./ m); f["$g/xH2"] = Float32.(S[:, :, p, 4] ./ m)
        f["$g/depth_frac"] = Float32.(S[:, :, p, 5] ./ wb[p])
        # column density N_H [cm^-2]: mass(code)->  use sum(m*rho)/... : N_H = int n_H dz = <n_H>_vol * depth ; here from mass: n_H dz = nHm*sum(rho dz) ; rho dz = m/(fb pixel area)
        f["$g/NH"] = Float32.(snap.nHm .* S[:, :, p, 1] ./ (snap.fb * pw[p]^2) .* pcbox * 3.0857e18)
        attributes(f[g])["width_pc"] = widths[p]
    end
    a = attributes(f); a["z"] = z; a["nHmax"] = snap.nHmax; a["widths_pc"] = widths; a["pcbox"] = pcbox; a["Tpeak"] = Float64(cells[ipk_l].T[ipk_n]); a["xH2peak"] = Float64(cells[ipk_l].xH2[ipk_n])
    a["dxmin_pc"] = minimum(c.dx for c in cells) * pcbox; a["centre"] = collect(c0); a["h"] = h; a["L"] = L
    a["levels"] = [c.l for c in cells]; a["dx_pc"] = [c.dx * pcbox for c in cells]
end
println("wrote ", outh5, "\n===== EXIT 0 =====")
