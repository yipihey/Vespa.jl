using CUDA, Printf
n = 1<<29   # 4 GiB of Float64... use bytes
N = 2^30    # elements Float32 = 4 GiB
h = Array{Float32}(undef, N); Threads.@threads for i in 1:64; r=(i-1)*(N÷64)+1:i*(N÷64); fill!(view(h,r), 1f0); end
t=@elapsed CUDA.pin(h); @printf("pin 4GiB: %.2fs\n", t)
d = CUDA.zeros(Float32, N)
s1=CuStream(); s2=CuStream(); d2=CUDA.zeros(Float32,N)
h2=Array{Float32}(undef,N); Threads.@threads for i in 1:64; r=(i-1)*(N÷64)+1:i*(N÷64); fill!(view(h2,r), 1f0); end; CUDA.pin(h2)
for rep in 1:2
 t=@elapsed (unsafe_copyto!(pointer(d),pointer(h),N;async=true); CUDA.synchronize()); @printf("H2D %.1f GB/s\n", 4*1.073741824/t)
 t=@elapsed (unsafe_copyto!(pointer(h),pointer(d),N;async=true); CUDA.synchronize()); @printf("D2H %.1f GB/s\n", 4*1.073741824/t)
 t=@elapsed (CUDA.stream!(s1) do; unsafe_copyto!(pointer(d),pointer(h),N;async=true); end; CUDA.stream!(s2) do; unsafe_copyto!(pointer(h2),pointer(d2),N;async=true); end; CUDA.synchronize(s1);CUDA.synchronize(s2)); @printf("H2D+D2H concurrent %.1f GB/s total (each %.1f)\n", 8*1.073741824/t, 4*1.073741824/t)
end
