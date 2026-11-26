# icplan.jl — IC-fast 4 (docs/zoomlpt/reports/IC_fast4.md): capacity planner for the deep-zoom IC setup (scripts/p17/prepare17.jl + MUSIC noise_only).
#
# `ic_layout` reproduces the layout rules of prepare17 (tiers, MUSIC patch extents and padding, the half-box rule) for a particle level and gives the
# per-level grid sizes; `ic_layout_meta` reads them from a MUSIC noise dump (meta.txt).  `ic_plan(lay; host_budget, device_budget, pinned_budget)`
# returns, stage by stage, what stays in core and what streams (the same selection rules the code applies at run time), the chunk sizes, the predicted
# peak host RSS / pinned / device bytes and the wall time, and REFUSES (ok = false, with the reason) a plan over any budget.
#
# Memory terms are the arrays the code holds (bytes per cell / element, see the comments); each stage's host term is scaled by a calibration factor
# fitted to the measured per-stage peaks (prepare17 mem.toml) at levels 26, 27 and 28 (`IC_PLAN_CAL`, report §2).  Wall times are work x rate, the
# rates fitted to the same runs.

"the 7 layout inputs of prepare17 (P16 settings: R_f = 32.8 kpc/h, R_T = 33 R_L, z_end = 15) for the selected P13c target"
const IC_PLAN_TARGET = (; L=16384.0, R_L=0.012623640761905568, R_f=32.8247e-3, RT_RL=33.0, w_factor=0.64, used=0.7)

"""
    ic_layout(level; n_tiers = nothing, levelmin = 9, target = IC_PLAN_TARGET) -> NamedTuple

The prepare17 layout at particle level `level`: tiers (many_level_layout), the MUSIC padding from the used-fraction rule with the final cover radius,
per-level Poisson sizes n (cells per axis, MUSIC rounds 2G/dx up to even + 2-4 cells), the noise patches np (TF grid + 2 x margin 4), and estimates of the
element counts (outside / inside sources, particles, table sets) from the tier shells.  `n_tiers = nothing`: the smallest J that satisfies the
half-box rule.  Errors with the rule that fails if no layout exists.
"""
function ic_layout(level::Int; n_tiers=nothing, levelmin::Int=9, target=IC_PLAN_TARGET)
    L = target.L; RL = target.R_L; R_f = target.R_f; R_T0 = target.RT_RL * RL; wf = target.w_factor; used = target.used
    dxf = L / 2.0^level
    Js = n_tiers === nothing ? (4:14) : (n_tiers:n_tiers)
    lasterr = ""
    for J in Js
        lay = try
            many_level_layout(; R_f, R_T=R_T0, dx_f=dxf, L, R_L=RL, levelmin, w_factor=wf, n_tiers=J)
        catch err
            lasterr = sprint(showerror, err); continue
        end
        lmax = lay.lmax; h_top = lay.h_top; R_S0 = R_T0 * (1 + wf); Rcov0 = R_S0 + 2h_top + h_top
        E_f = (R_f + 7 * dxf) / used + dxf
        okpad(G) = all(t -> (t.j == J - 1 ? Rcov0 : t.r_out) + 3.5 * t.d <= used * G[lmax-t.j-levelmin+1] * (1 + 1e-9), lay.tiers)
        pad = 16; G = music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
        bad = false
        while !okpad(G)
            pad += 1; G = music_patch_extents(; E_f, lmax, levelmin, padding=pad, L)
            2 * G[2] > L / 2 && (bad = true; lasterr = "padding $pad breaks MUSIC's half-box rule (2 G[2] > L/2)"; break)
        end
        bad && continue
        n = Int[2^levelmin]; tfn = Int[2^levelmin]
        for l in levelmin+1:lmax
            g = 2 * G[l-levelmin+1] / (L / 2.0^l)
            push!(n, 2 * ceil(Int, g / 2) + (l == lmax ? 4 : 2)); push!(tfn, n[end] + 8)
        end
        np = [i == 1 ? tfn[1] : tfn[i] + 8 for i in eachindex(tfn)]
        # element counts: tier shells (particles = lay.n_total), the coarse levels' shells between their covers, the top grid
        nshell = Float64[]
        for l in levelmin+1:lmax-J
            dxl = L / 2.0^l; ro = used * G[l-levelmin+1] - 3.6 * dxl; ri = l == lmax - J ? Rcov0 : used * G[l-levelmin+2] - 3.6 * L / 2.0^(l + 1)
            push!(nshell, max(0.0, 4π / 3 * (ro^3 - ri^3) / dxl^3))
        end
        N_top = Float64(2^levelmin)^3
        N_part = lay.n_total
        N_out = N_top + sum(nshell; init=0.0) + N_part * 1.0
        return (; level, levelmin, lmax, J, pad, G, n, np, tfn, h_top, NB=lay.NB, N_part, N_out, N_in=N_part * 1.0, N_inner=N_part * 1.27, N_rem=N_out - N_part * 1.27 > 0 ? 0.28 * (N_out - N_part) : 0.0,
                twoG2=2G[2], estimated=true)
    end
    error("ic_layout(level = $level, levelmin = $levelmin): no layout: $lasterr")
end

"""
    ic_layout_meta(dir; level, counts = nothing) -> the layout NamedTuple of `ic_layout` with the grid sizes of a MUSIC noise dump (`dir/meta.txt`)
`counts` = (; N_out, N_in, N_part, N_inner, N_rem) measured (driver.log) to replace the estimates.
"""
function ic_layout_meta(dir; level::Int, n_tiers=nothing, counts=nothing, target=IC_PLAN_TARGET)
    m = DeepDisp.noise_meta(dir)
    base = ic_layout(level; n_tiers, levelmin=m.levelmin, target)
    n = [m.lev[l].p_n[1] for l in m.levelmin:m.levelmax]; tfn = [m.lev[l].tf_n[1] for l in m.levelmin:m.levelmax]
    np = [l == m.levelmin ? tfn[1] : tfn[l-m.levelmin+1] + 2m.margin for l in m.levelmin:m.levelmax]
    c = counts === nothing ? (; base.N_out, base.N_in, base.N_part, base.N_inner, base.N_rem) : counts
    return merge(base, (; n, np, tfn, estimated=counts === nothing), c)
end

"""
    IC_PLAN_CAL

Calibration of the host terms (measured peak / modelled bytes per stage, levels 26-28) and the wall-time rates (s per unit of work).  See IC_fast4.md §2.
"""
const IC_PLAN_CAL = Dict{String,Float64}(
    # host-RSS scale per stage (fitted; 1.0 = the bare array bytes of the model)
    # IC-fast 5 (scripts/icfast/plan_cal5.jl): least-squares fits to the round-4 GPU stages of levels 26 (l26d), 27 (l27), 28 (l28final), measured counts
    "h_music" => 1.0, "h_conv" => 1.274, "h_deepdisp" => 1.335, "h_assembly" => 1.335, "h_table" => 1.291, "h_base" => 6e9,
    # wall rates
    "t_music_cell" => 2.6e-8,       # s x threads per PANPHASIA cell (two passes, 9 components) at <= 64 threads, linear
    "t_music_fft" => 1.1e-9,        # s per np^3 log2(np^3) at 32 threads (FFTW + build loops)
    "t_conv_dev" => 1.4e-9,         # s per padded cell per TF, in-core Float64 (device convolution + host reads)
    "t_conv_ooc" => 6.0e-9,         # s per padded cell per TF, out of core (Path B Float64)
    "t_dd_core" => 4.5e-9,          # s per level cell per chain-output-equivalent, in-core level (P = 2n solves, fits, gathers)
    "t_dd_host" => 1.6e-8,          # the same, host-resident level (Path B traffic + z-slab streaming)
    "t_assembly" => 2.0e-8,         # s per source element (both fields)
    "t_setup" => 5.0e-8,            # s per outside element (checks, mean_psi, nested_setup, frames)
    "t_table_direct" => 4.2e-9,     # s per inner element per D node (direct sum, 33 nodes)
    "t_table_other" => 1.0e-9,      # s per (inner + remainder) element per node (positions, deposits, r_min)
    "t_table_upload" => 5.0e-11,    # s per element-byte streamed once (pinned, ~20 GB/s)
    "t_particles" => 1.2e-7,        # s per particle (hybrid + ics writes; host task, overlapped with the table)
    # Panphasia GPU (Panphasia_GPU.md): lib/Panphasia on the device
    "t_pan_dev" => 2.4e-8,          # s per noise cell, spectra on the device (cells + FFTs; level-28 run: 596^3 5.5 s, 840^3 13.6 s)
    "t_pan_host" => 3.6e-8,         # s per noise cell, spectra in (pinned) host memory (level 28: 1576^3 140 s)
    "t_meta" => 10.0,               # s: MUSIC noise_external (meta.txt + the two kernel tables)
)

_gb(x) = x / 1e9
"""
    ic_plan(lay; host_budget = 1.4e12, device_budget = 44 * 2^30, pinned_budget = 600e9, music_threads = 32, music_cell_threads = 32, cal = IC_PLAN_CAL)

Stage-by-stage plan (vector of NamedTuples: stage, mode, chunk, host, pinned, device, wall), peaks and totals; `ok = false` with `refused` = the stages
over budget.  Host RSS is that of the GPU-stage process; MUSIC is a separate process whose RSS is added while both run (the convolution overlaps PANPHASIA).
"""
function ic_plan(lay; host_budget=1.4e12, device_budget=44 * 2^30, pinned_budget=600e9, music_threads=32, music_cell_threads=music_threads, cal=IC_PLAN_CAL,
                 conv_budget=28 * 2^30, resident_budget=34 * 2^30, nest_budget=30 * 2^30, ooc_engine=30 * 2^30, conv_engine=20 * 2^30, ooc_host_group=200e9,
                 noise_gen::Symbol=:music, pan_dev_gib=32, pan_nspec=3, pan_ts::Int=8, pan_fused::Bool=false, pan_nspec_fused::Int=2, geo_qm::Bool=true, cropC::Bool=false, ooc_group::Int=0, ics_v2::Bool=false, cufft_frac::Real=0.0,
                 level_stream::Bool=false, no_table_only::Bool=false, finest_stream::Bool=false, lvl_frac::Real=0.12)
    # l29-run (docs/zoomlpt/reports/level29.md) -- DESIGN PROJECTION, not yet implemented in prepare17:
    # level_stream: noise -> convolution -> DeepDisp per level, Float32 densities, two adjacent levels held, per-level outputs (gathered psi, zone-F accumulators) on NVMe
    #   (gathered blocks / sources / geometry are O(lvl_frac x all elements) in memory);  no_table_only: the table's zone-F elements are never materialised (accumulated per level);
    #   finest_stream: the finest DeepDisp level keeps only delta + psi (4 Float32 fields) on the host, T / psi2 on NVMe, S slab-wise.
    # ooc_group = 1: DeepDisp Path B one output spectrum pinned at a time (DEEPDISP_OOC_GROUP); ics_v2: particles written as produced (deepzoom-ics/2, P17_ICS_FORMAT=2)
    # IC-fast 5: pan_ts = bytes per real of the stored PANPHASIA spectra (8: round 4, 4: Float32, the round-5 default); pan_fused = the spectrum hand-off
    # (in-core levels: device spectrum, no noise array; out-of-core levels: pan_nspec_fused blocked host spectra, pinned, that also hold the convolution's
    # output spectra: no noise array, no Path B input spectrum / output pool); geo_qm = false: the tier geometry stores sel only (round-5 saving #5)
    st = NamedTuple[]
    n = lay.n; np = lay.np; tfn = lay.tfn; N = Float64.(n) .^ 3; NP = Float64.(np) .^ 3; NTF = Float64.(tfn) .^ 3; nl = length(n); nT = 2
    base = cal["h_base"]
    # ---- MUSIC noise (separate process): PANPHASIA holds 5 + 1 real arrays of the largest remapped patch (Float64); dumps one level at a time
    h_mus = cal["h_music"] * 6 * 8 * maximum(NP)
    cells = sum(NP); w_mus = cal["t_music_cell"] * cells / music_cell_threads + cal["t_music_fft"] * sum(NP .* log2.(NP)) * (32 / min(music_threads, 32))
    pan_host = 0.0; pan_dev = 0.0; w_pan = 0.0
    if noise_gen == :gpu
        # Panphasia GPU: MUSIC writes only meta + kernel tables; each level's noise on the device (lib/Panphasia: pan_nspec half-spectra of the patch on the
        # device up to pan_dev_gib, else in host memory staged through the device) inside the convolution stage of the GPU process
        S = [16.0 * (np[i] ÷ 2 + 1) * np[i] * np[i] for i in 1:nl]
        hostlev = [pan_nspec * S[i] > pan_dev_gib * 2^30 for i in 1:nl]
        pan_host = maximum(i -> hostlev[i] ? max(pan_nspec * S[i] * pan_ts / 8, S[i] * pan_ts / 8 + 8 * NP[i]) : 0.0, 1:nl)
        pan_dev = maximum(i -> (hostlev[i] ? 0.0 : pan_nspec * S[i]) + min(6e9, 1.2 * 9 * 8 * NP[i] / np[i] * 64), 1:nl)
        w_pan = sum(i -> (hostlev[i] ? cal["t_pan_host"] : cal["t_pan_dev"]) * NP[i] * (pan_nspec == 2 ? 1.6 : 1.0), 1:nl) + 25.0   # + kernel compilation
        h_mus = 1e9; w_mus = cal["t_meta"]
        push!(st, (; stage="music_meta", mode="CPU, MUSIC noise_external (meta + kernel tables only)", chunk="-", host=h_mus, pinned=0.0, device=0.0, wall=w_mus, process=:music))
    else
        push!(st, (; stage="music_noise", mode="CPU, one level at a time (separate process)", chunk="-", host=h_mus, pinned=0.0, device=0.0, wall=w_mus, process=:music))
    end
    # ---- convolution (device per level; out of core beyond conv_budget)
    convmode = [i == 1 ? "in-core" : (DeepDisp._conv_bytes((np[i], np[i], np[i]), (np[i-1], np[i-1], np[i-1]), nT) > conv_budget ? "OOC" : "in-core") for i in 1:nl]
    iooc = findall(==("OOC"), convmode)
    pin_conv = isempty(iooc) ? 0.0 : maximum(16.0 * (np[i] ÷ 2 + 1) * np[i] * np[i] * (1 + nT) for i in iooc)
    fused = noise_gen == :gpu && pan_fused
    # the noise array (8 np^3) and its conversion copy exist only without the hand-off; fused OOC levels: the blocked spectra are the only pinned term
    noisearr = fused ? 0.0 : 2 * 8 * maximum(NP)
    fused && (pin_conv = isempty(iooc) ? 0.0 : maximum(pan_nspec_fused * 2.0 * pan_ts * (np[i] ÷ 2 + 1) * np[i] * np[i] for i in iooc))
    fieldsC = level_stream ? nT * 4.0 * maximum(i -> NTF[i] + (i > 1 ? NTF[i-1] : 0.0), 1:nl) : nT * 8 * sum(NTF)
    h_conv = cal["h_conv"] * (fieldsC + noisearr + nT * 8 * (nl > 1 ? NP[end-1] : 0.0) + (fused ? pin_conv : 0.0)) + base
    ccrop(i) = (K = DeepDisp._conv_K((np[i] ÷ 2, np[i] ÷ 2, np[i] ÷ 2)); 16.0 * (K[1] + 1) * (2K[2] + 1) * (2K[3] + 1))      # IC-fast 5: cropped splice spectra
    cdev(i) = (b = 16.0 * (np[i] ÷ 2)^3; b <= 12 * 2^30 ? b : 0.0)                                                          # the coarse block's FFT, if on the device
    dev_conv = maximum(i -> convmode[i] == "OOC" ? conv_engine + (cropC ? nT * ccrop(i) + cdev(i) : nT * 16 * (np[i] ÷ 4 + 1) * (np[i] ÷ 2)^2) : DeepDisp._conv_bytes((np[i], np[i], np[i]), (i > 1 ? np[i-1] : 0, i > 1 ? np[i-1] : 0, i > 1 ? np[i-1] : 0), nT), 1:nl)
    w_conv = sum(convmode[i] == "OOC" ? cal["t_conv_ooc"] * NP[i] * nT : cal["t_conv_dev"] * NP[i] * nT for i in 1:nl)
    noise_gen == :gpu && !fused && (h_conv += pan_host; dev_conv = max(dev_conv, pan_dev); w_conv += w_pan)
    fused && (dev_conv = max(dev_conv, pan_dev); w_conv += w_pan)
    push!(st, (; stage="convolution", mode=(noise_gen == :gpu ? "Panphasia GPU + " : "") * (isempty(iooc) ? "all levels in-core (Float64)" : "levels $(lay.levelmin .+ iooc .- 1) out of core (Path B Float64), rest in-core"),
               chunk=isempty(iooc) ? "-" : "pencil blocks c = $(DeepDisp_pencil(conv_engine, np[end], 8))", host=h_conv, pinned=pin_conv, device=dev_conv, wall=w_conv, process=:gpu))
    # ---- DeepDisp (4 chains: order-2 + filtered order-1, inside and outside; one level at a time)
    fields = level_stream ? nT * 4.0 * maximum(i -> N[i] + (i > 1 ? N[i-1] : 0.0), 1:nl) : nT * 8 * sum(N)                                        # the MUSIC density hierarchies (Float64), both fields
    geo = 2 * (geo_qm ? 32.0 : 8.0) * (lay.N_out + lay.N_in) * (level_stream ? lvl_frac : 1.0)       # tier geometry: sel (Int64) [+ qm (3 Float64), dropped in round 5] per element and field
    blocks = (72.0 + 8) * (lay.N_out + lay.N_in) * (level_stream ? lvl_frac : 1.0)    # gathered psi blocks (3 chains x 3 Float64) + the delta selection
    ddmode = [i == 1 ? "root" : (ka_level_bytes_plan(n[i], i < nl) > resident_budget ? "host" : "in-core") for i in 1:nl]
    ih = findall(==("host"), ddmode)
    Nh = isempty(ih) ? 0.0 : N[ih[end]]
    lvl_fields = isempty(ih) ? 0.0 : (finest_stream ? 4.0 * 4 * Nh : 4.0 * 11 * Nh + 8 * Nh)          # the host level's Float32 fields (psi 3, T 6, S, Sw) + the delta / D copy
    pin_dd = isempty(ih) ? 0.0 : maximum(i -> (P = 2n[i]; 8.0 * (P ÷ 2 + 1) * P * n[i] * (1 + min(ooc_group > 0 ? ooc_group : 3, floor(Int, ooc_host_group / (8.0 * (P ÷ 2 + 1) * P * n[i]))))), ih)
    h_dd = cal["h_deepdisp"] * (fields + geo + blocks + lvl_fields) + base
    # host levels: the engine budget during the fine solves (the footprint blocks wait on the host), the coarse-footprint solves before them
    # (parent state 14 (n/2)^3 Float32 + the parity buffers 3 Q^3 complex, Q = n/2)
    # IC-fast 5: + the cuFFT work areas of the level's resident solve (outside the pool; cufft_frac x the Float32 half spectrum of P = 2n, measured with
    # cufftEstimateMany in scripts/icfast/test_cardroute_gpu.jl); the routing (deepdisp_ka.jl _iso_card_ok) sends a solve that would exceed the card elsewhere
    cwork(m) = cufft_frac * 8.0 * (m + 1) * (2m)^2
    dev_dd = max(maximum(i -> ddmode[i] == "in-core" ? ka_level_bytes_plan(n[i], i < nl) + cwork(n[i]) : 0.0, 2:nl), isempty(ih) ? 0.0 : max(ooc_engine, finest_stream ? 0.0 : 4.0 * 14 / 8 * Nh + 24.0 * Nh / 8))   # finest_stream: the footprint state is host-resident (coarse-footprint solves through Path B)
    ddmode[1] = DeepDisp.ka_root_bytes((n[1], n[1], n[1]), 2) > resident_budget ? "host" : "in-core"
    ddmode[1] == "host" && pushfirst!(ih, 1)
    w_dd = sum(i -> (ddmode[i] == "host" ? cal["t_dd_host"] : cal["t_dd_core"]) * N[i] * (12 + 3 + 3), 2:nl)      # outputs per level: order-2 9 + 3, order-1 3 (x2 fields / 2)
    push!(st, (; stage="deepdisp", mode=isempty(ih) ? "all levels in-core" : "levels $(lay.levelmin .+ ih .- 1) host-resident (Path B + z-slabs), rest in-core",
               chunk=isempty(ih) ? "-" : "pencil c = $(DeepDisp_pencil(ooc_engine, 2n[end], 4)), z-slab $(max(1, floor(Int, 4 * 2^30 / (28 * n[end]^2))))",
               host=h_dd, pinned=pin_dd, device=dev_dd, wall=w_dd, process=:gpu))
    # ---- assembly of the NestedSources (blocks + the assembled copies alive together), then the fields are freed
    srcb = (24.0 + 8 + 1 + 8 + 72) * (lay.N_out + lay.N_in) * (level_stream ? lvl_frac : 1.0)
    h_asm = cal["h_assembly"] * (fields + blocks + srcb) + base
    push!(st, (; stage="assembly", mode="host, threaded", chunk="-", host=h_asm, pinned=0.0, device=0.0, wall=cal["t_assembly"] * (lay.N_out + lay.N_in), process=:gpu))
    # ---- nested_setup / valid range / frames (host), table (device: resident or streamed), particles + writes (host task)
    nab = no_table_only ? 0.0 : lay.N_inner + lay.N_rem
    nb = _nest_bytes_plan(nab)
    tabmode = nb > nest_budget ? "streamed" : "resident"
    pin_tab = tabmode == "streamed" ? 76.0 * nab : 0.0
    ns_b = (8.0 * 4) * lay.N_out * (level_stream ? lvl_frac : 1.0)                                    # nested_setup: index / weight vectors over the outside set
    part_b = (24.0 * 4 + 16) * lay.N_part                           # hybrid particles: xrel, p, prel, qrel (3 Float64 each), V, level
    ics_v2 && (part_b = 1.0 * lay.N_part)                          # deepzoom-ics/2 streamed writer: O(block) + the level byte
    h_tab = cal["h_table"] * (srcb + ns_b + 4.0 * 19 * nab + part_b) + base
    dev_tab = tabmode == "streamed" ? 80.0 * min(nab, 2.0^26) + 2 * 33 * 4 * (3 * 48)^3 : nb + 2 * 4 * (3 * 48)^3
    w_tab = 33 * (cal["t_table_direct"] * lay.N_inner + cal["t_table_other"] * (lay.N_inner + lay.N_rem)) + cal["t_table_upload"] * 80 * nab * (tabmode == "streamed" ? 1 : 1)
    push!(st, (; stage="setup+table", mode="table $tabmode" * (tabmode == "streamed" ? " ($(cld(round(Int, nab), 1 << 26)) chunks of 64 Mi elements, each uploaded once)" : ""),
               chunk=tabmode == "streamed" ? "64 Mi elements" : "-", host=h_tab, pinned=pin_tab, device=dev_tab,
               wall=cal["t_setup"] * lay.N_out + max(w_tab, cal["t_particles"] * lay.N_part), process=:gpu))
    # ---- peaks and budget check
    gpu = [s for s in st if s.process == :gpu]
    peak_host = maximum(s.host for s in gpu); peak_pin = maximum(s.pinned for s in st); peak_dev = maximum(s.device for s in st)
    peak_both = max(peak_host, st[2].host + h_mus)                  # the convolution runs while MUSIC holds its arrays
    wall = (noise_gen == :gpu ? w_mus + w_conv : max(w_mus, w_conv)) + sum(s.wall for s in gpu[2:end])
    refused = String[]
    peak_both > host_budget && push!(refused, @sprintf("host RSS %.0f GB > budget %.0f GB (%s)", _gb(peak_both), _gb(host_budget),
                                                       join([s.stage for s in st if (s.process == :gpu ? s.host : s.host + st[2].host) > host_budget], ", ")))
    peak_pin > pinned_budget && push!(refused, @sprintf("pinned %.0f GB > budget %.0f GB", _gb(peak_pin), _gb(pinned_budget)))
    peak_dev > device_budget && push!(refused, @sprintf("device %.1f GiB > budget %.1f GiB", peak_dev / 2^30, device_budget / 2^30))
    nvme = level_stream ? (72.0 + 8 + 33) * (lay.N_out + lay.N_in) + (finest_stream && !isempty(ih) ? 4.0 * 9 * Nh : 0.0) : 0.0
    return (; level=lay.level, lay, nvme, stages=st, peak_host, peak_both, peak_pinned=peak_pin, peak_device=peak_dev, wall, ok=isempty(refused), refused)
end
ka_level_bytes_plan(n, haschild) = DeepDisp.ka_level_bytes((n, n, n), 2, haschild)
_nest_bytes_plan(nab) = nab * (12 * 6 + 8)
"StreamFFT Path B pencil width for a device budget (3 slots, 0.6 of a slot, input + output pencil of P^2 complex of `s`-byte reals)"
DeepDisp_pencil(budget, P, s) = max(1, floor(Int, budget / 3 * 0.6 / (2 * P * P * 2s * 1.15)))

"print a plan as a table"
function print_plan(io::IO, p)
    @printf(io, "IC plan, particle level %d: levelmin %d, %d tiers, padding %d, 2G[2] = %.0f; finest patch %d^3 (noise %d^3); %s counts: outside %.3g, inside %.3g, particles %.3g, table inner+rem %.3g\n",
            p.level, p.lay.levelmin, p.lay.J, p.lay.pad, p.lay.twoG2, p.lay.n[end], p.lay.np[end], p.lay.estimated ? "estimated" : "measured", p.lay.N_out, p.lay.N_in, p.lay.N_part, p.lay.N_inner + p.lay.N_rem)
    @printf(io, "  %-12s %-74s %9s %9s %9s %8s\n", "stage", "mode", "host GB", "pinned GB", "device GB", "wall s")
    for s in p.stages
        @printf(io, "  %-12s %-74s %9.0f %9.0f %9.1f %8.0f\n", s.stage, first(s.mode, 74), _gb(s.host), _gb(s.pinned), _gb(s.device), s.wall)
    end
    @printf(io, "  peak host RSS %.0f GB (GPU stage; with MUSIC running %.0f GB), pinned %.0f GB, device %.1f GiB; wall %.0f s (%.1f min) -> %s\n",
            _gb(p.peak_host), _gb(p.peak_both), _gb(p.peak_pinned), p.peak_device / 2^30, p.wall, p.wall / 60, p.ok ? "OK" : "REFUSED: " * join(p.refused, "; "))
end
print_plan(p) = print_plan(stdout, p)
