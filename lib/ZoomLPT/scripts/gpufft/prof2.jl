using StreamFFT, CUDA, Printf, Random
N=1024; T=Float32
A = StreamFFT.pinned_array(Complex{T},N,N,N); Threads.@threads for k in 1:N; rand!(Random.Xoshiro(k), reinterpret(T, vec(view(A,:,:,k)))); end
out = StreamFFT.pinned_array(Complex{T},N,N,N)
e=StreamFFT.Engine(T; path=:B, budget=18*2^30)
B=fft3_blocked(e,A); ifft3_blocked(e,B,out); B=fft3_blocked(e,A); ifft3_blocked(e,B,out)
CUDA.cuProfilerStart()
t0=time(); B=fft3_blocked(e,A); CUDA.synchronize(); t1=time(); ifft3_blocked(e,B,out); CUDA.synchronize(); t2=time()
CUDA.cuProfilerStop()
@printf("fwd %.2f inv %.2f\n", t1-t0, t2-t1)
