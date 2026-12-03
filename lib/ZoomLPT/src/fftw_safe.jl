# Pinned FFTW spawn callback (FFTW.jl#236).  Same code as ~/.julia/config/startup.jl; kept here so ZoomLPT is safe
# under `--startup-file=no` and on machines without that startup file.  Idempotent.
#
# FFTW.jl's stock callback `@spawn`s one task per chunk and waits in `@sync`.  FFTW re-enters it from its own workers
# and a task waiting inside FFTW's C frames can resume on another OS thread, which segfaults in `spawn_apply`.
# Repro (Julia 1.12.6, FFTW.jl 1.10, FFTW_jll 3.3.12): 762^3 Float64 rfft+irfft, FFTW.set_num_threads(8), julia -t 8
# and the DeepDisp L9..L25 chain at level 10.  Pinning (t.sticky = true) every waiting task removes the crash.
function _fftw_safe_spawnloop(f::Ptr{Cvoid}, fdata::Ptr{Cvoid}, elsize::Csize_t, num::Cint, ::Ptr{Cvoid})
    t = current_task(); sticky = t.sticky; t.sticky = true
    try
        @sync for i in 0:num-1
            Threads.@spawn ccall(f, Ptr{Cvoid}, (Ptr{Cvoid},), fdata + elsize * i)
        end
    finally
        t.sticky = sticky
    end
    return nothing
end

const _LIBDL_ID = Base.PkgId(Base.UUID("8f399da3-3557-5675-b5ff-fb832c97cbdb"), "Libdl")   # stdlib; avoids a Project.toml dep
const _FFTW_SAFE_CB = Ref{Ptr{Cvoid}}(C_NULL)

"Install the pinned FFTW spawn callback (no-op for one thread, a non-FFTW provider, or `FFTW_STOCK_CALLBACK=1`)."
function install_fftw_safe_callback()
    (FFTW.fftw_provider == "fftw" && Threads.nthreads() > 1 && get(ENV, "FFTW_STOCK_CALLBACK", "0") != "1") || return false
    Dl = Base.require(_LIBDL_ID)
    _FFTW_SAFE_CB[] = @cfunction(_fftw_safe_spawnloop, Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t, Cint, Ptr{Cvoid}))
    Dl.dlopen(FFTW.libfftw3); Dl.dlopen(FFTW.libfftw3f)   # FFTW's own lazy init (stock callback) first
    for (lib, sym) in ((FFTW.libfftw3_no_init, :fftw_threads_set_callback), (FFTW.libfftw3f_no_init, :fftwf_threads_set_callback))
        p = Dl.dlsym(Dl.dlopen(lib), sym)
        ccall(p, Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), _FFTW_SAFE_CB[], C_NULL)
    end
    return true
end
