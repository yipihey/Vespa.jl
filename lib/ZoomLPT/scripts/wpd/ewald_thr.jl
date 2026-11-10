# Ewald reference: reduced potential gradient g=-∇Φ of neutral point charges Q at X (periodic box L)
function ewald_accel(Xe::Matrix{Float64}, Q::Vector{Float64}, P::Matrix{Float64}, L::Float64; αL=5.0, nmax=8)
    α = αL / L
    # k-space
    ks = Vector{NTuple{3,Float64}}(); 
    for a in -nmax:nmax, b in -nmax:nmax, c in -nmax:nmax
        (a,b,c)==(0,0,0) && continue
        a*a+b*b+c*c > nmax^2 && continue
        push!(ks,(2π*a/L,2π*b/L,2π*c/L))
    end
    nk=length(ks)
    # structure factor S(k)=Σ Q e^{-ik x}
    S = zeros(ComplexF64,nk)
    Threads.@threads for ik in 1:nk
        k=ks[ik]; s=0.0im
        for e in axes(Xe,2)
            s += Q[e]*cis(-(k[1]*Xe[1,e]+k[2]*Xe[2,e]+k[3]*Xe[3,e]))
        end
        S[ik]=s
    end
    g=zeros(3,size(P,2))
    # Φ = -(1/4π) Σ Q [ Σ_n erfc(αr)/r + (4π/L³) Σ_k e^{-k²/4α²}/k² cos(k·r) ]
    # g = -∇Φ = (1/4π) Σ Q ∇[...]
    Threads.@threads for ip in axes(P,2)
        gx=zeros(3)
        # k-space: ∇ cos(k·r) summed -> Re[ i k * conj? ]: Σ_j Q_j cos(k·(x-xj)) = Re[e^{ik x} S(k)]
        for ik in 1:nk
            k=ks[ik]; k2=k[1]^2+k[2]^2+k[3]^2
            w=exp(-k2/(4α^2))/k2*4π/L^3
            ph=cis(k[1]*P[1,ip]+k[2]*P[2,ip]+k[3]*P[3,ip])*S[ik]
            # ∇ Re[ph] = Re[i k ph] = -k Im[ph]
            for c in 1:3; gx[c]+= -w*k[c]*imag(ph); end
        end
        # real space
        for e in axes(Xe,2)
            d=(P[1,ip]-Xe[1,e],P[2,ip]-Xe[2,e],P[3,ip]-Xe[3,e])
            d=(d[1]-L*round(d[1]/L),d[2]-L*round(d[2]/L),d[3]-L*round(d[3]/L))
            for n1 in -1:1, n2 in -1:1, n3 in -1:1
                r1=d[1]+n1*L; r2=d[2]+n2*L; r3=d[3]+n3*L
                r=sqrt(r1^2+r2^2+r3^2); r<1e-12 && continue
                # d/dr [erfc(αr)/r] = -erfc(αr)/r² - 2α/√π e^{-α²r²}/r
                dd = -erfc(α*r)/r^2 - 2α/sqrt(π)*exp(-α^2*r^2)/r
                f=Q[e]*dd/r
                gx[1]+=f*r1; gx[2]+=f*r2; gx[3]+=f*r3
            end
        end
        g[:,ip]=gx./(4π)
    end
    return g
end
