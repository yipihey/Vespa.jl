"""
    Panphasia

PANPHASIA Gaussian white noise (Jenkins 2013; Jenkins & Booth 2013) as computed by MUSIC2-deep's PANPHASIA plugin (music2-deep-fast:
ext/panphasia/*.f + src/plugins/random_panphasia.cc), on KernelAbstractions backends (CPU and CUDA from one source).  The cell properties
(octree Legendre coefficients + independent field) are bit-identical to the Fortran; the spectral build follows fill_grid up to FFT round-off.
See docs/zoomlpt/reports/Panphasia_GPU.md.
"""
module Panphasia
using KernelAbstractions, FFTW, LinearAlgebra, Printf, StaticArrays, Adapt, Atomix
const KA = KernelAbstractions
include("lecuyer.jl")
include("transcend.jl")
include("octree.jl")
include("ddmath.jl")
include("exceptions.jl")
include("descriptor.jl")
include("kernels.jl")
include("build.jl")
include("spectrum.jl")
include("meta.jl")
Adapt.adapt_structure(to, t::DDTr) = DDTr(adapt(to, t.keys), adapt(to, t.vals), t.mask)
Adapt.adapt_structure(to, t::ZivTr) = ZivTr(adapt(to, t.keys), adapt(to, t.vals), t.mask)
end
