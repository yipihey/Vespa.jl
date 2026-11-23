using Serialization, Printf, Statistics
s=deserialize(ARGS[1]); println(keys(s)); println("z=",s.z)
nHm(z)=0.76*0.0488911*0.6766^2*1.87847e-29/1.6735e-24*(1+z)^3
nm=nHm(s.z)
for ce in s.cells
    n=ce.rho .* nm; T=ce.T; x=ce.xH2
    @printf("L%d dx=%.4g ncell=%d  nH[%.2g,%.2g] T med %.0f  xH2 med %.2e  p10 %.2e p90 %.2e\n",ce.l,ce.dx,length(n),minimum(n),maximum(n),median(T),median(x),quantile(x,.1),quantile(x,.9))
end
# hot dense gas: T>1500 & n>0.1
n=vcat([ce.rho.*nm for ce in s.cells]...); T=vcat([ce.T for ce in s.cells]...); x=vcat([Float64.(ce.xH2) for ce in s.cells]...); hd=vcat([Float64.(ce.xHD) for ce in s.cells]...)
for (lab,m) in (("n>0.1",n.>0.1),("n>0.3&T>1500",(n.>0.3).&(T.>1500)),("n<0.01",n.<0.01),("0.01<n<0.1",(n.>0.01).&(n.<0.1)),("T<300",T.<300))
    any(m) && @printf("%-14s N=%d xH2 med %.2e [p10 %.2e p90 %.2e] max %.2e  T med %.0f  xHD med %.2e\n",lab,count(m),median(x[m]),quantile(x[m],.1),quantile(x[m],.9),maximum(x[m]),median(T[m]),median(hd[m]))
end
