using StreamFFT, CUDA, Printf, Random
N=parse(Int,ARGS[1]); T=Float32; pin = length(ARGS) < 2 || ARGS[2] == "pin"
A = pin ? StreamFFT.pinned_array(Complex{T},N,N,N) : Array{Complex{T}}(undef,N,N,N)
Threads.@threads for k in 1:N; rand!(Random.Xoshiro(k), reinterpret(T, vec(view(A,:,:,k)))); end
out = pin ? StreamFFT.pinned_array(Complex{T},N,N,N) : similar(A)
e=StreamFFT.Engine(T; path=:B, budget=18*2^30)
GB = sizeof(A)/1e9
for rep in 1:3
  reset_stats!(e); t=@elapsed B=fft3_blocked(e,A); @printf("[%s] fwd->blocked %.2f s (%.1f GB/s eff on %.1f GB)\n", pin ? "pinned" : "pageable", t, GB/t, GB)
  t2=@elapsed ifft3_blocked(e,B,out); @printf("   inv<-blocked %.2f s (%.1f GB/s); roundtrip err %.1e\n", t2, GB/t2, sqrt(sum(abs2, view(out,:,:,1:4).-view(A,:,:,1:4))/sum(abs2,view(A,:,:,1:4))))
  StreamFFT.report(e)
end
t=@elapsed X=fft3(e,A); @printf("std layout fwd %.2f s\n", t)
