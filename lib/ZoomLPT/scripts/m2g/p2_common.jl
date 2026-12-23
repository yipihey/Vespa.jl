# shared helpers for the P2 gates: reference dump reading, geometry, literal serial CPU oracle of interp_O7_fluxcorr (Float64)
using Printf, Statistics
include(joinpath(@__DIR__, "../../src/m2g_mg.jl"))
const MG_ = M2GMG
const NB = 4
function read_meta(refdir)
    geo = Dict{Int,MG_.Geo}()
    for l in eachline(joinpath(refdir, "log.txt"))
        p = split(l)
        if length(p) >= 13 && p[1] == "D" && p[2] == "f"
            geo[parse(Int, p[3])] = MG_.Geo((parse(Int, p[4]), parse(Int, p[5]), parse(Int, p[6])), (parse(Int, p[8]), parse(Int, p[9]), parse(Int, p[10])))
        end
    end
    return geo
end
function readref(refdir, tag, l, g::MG_.Geo; gh=false)
    n = g.n; d = gh ? (n[3]+2NB, n[2]+2NB, n[1]+2NB) : (n[3], n[2], n[1])
    A = Array{Float64,3}(undef, d...)
    open(io -> read!(io, A), joinpath(refdir, @sprintf("%s_L%02d.f64", tag, l)))
    return A
end
@inline lc(a, i, j, k) = a[k+NB+1, j+NB+1, i+NB+1]
@inline sc!(a, i, j, k, v) = (a[k+NB+1, j+NB+1, i+NB+1] = v)
interp6(f, x) = begin
    x2=x*x;x3=x2*x;x4=x3*x;x5=x4*x;x6=x5*x
    a=(f[1]-6f[2]+15f[3]-20f[4]+15f[5]-6f[6]+f[7])/720
    b=(-3f[1]+12f[2]-15f[3]+15f[5]-12f[6]+3f[7])/720
    c=(-5f[1]+60f[2]-195f[3]+280f[4]-195f[5]+60f[6]-5f[7])/720
    d=(15f[1]-120f[2]+195f[3]-195f[5]+120f[6]-15f[7])/720
    e=(4f[1]-54f[2]+540f[3]-980f[4]+540f[5]-54f[6]+4f[7])/720
    g=(-12f[1]+108f[2]-540f[3]+540f[5]-108f[6]+12f[7])/720
    a*x6+b*x5+c*x4+d*x3+e*x2+g*x+f[4]
end
i6l(f0,f1,f2,f3,f4,f5,f6)=4/2431*f0-24/1001*f1+4/7*f2+60/77*f3-6/13*f4+12/77*f5-5/221*f6
i6ll(f0,f1,f2,f3,f4,f5,f6)=-12/2431*f0+40/429*f1+4/3*f2-10/11*f3+28/39*f4-3/11*f5+28/663*f6
i6lll(f0,f1,f2,f3,f4,f5,f6)=-36/2431*f0+600/1001*f1+20/21*f2-100/77*f3+15/13*f4-36/77*f5+50/663*f6
i6r(f0,f1,f2,f3,f4,f5,f6)=i6l(f6,f5,f4,f3,f2,f1,f0)
i6rr(f0,f1,f2,f3,f4,f5,f6)=i6ll(f6,f5,f4,f3,f2,f1,f0)
i6rrr(f0,f1,f2,f3,f4,f5,f6)=i6lll(f6,f5,f4,f3,f2,f1,f0)
function fl(axis, idir, c, i, j, k)
    fac = -idir/180
    g(m) = axis==1 ? lc(c,i+m,j,k) : axis==2 ? lc(c,i,j+m,k) : lc(c,i,j,k+m)
    fac*(2g(-3)-25g(-2)+245g(-1)-245g(0)+25g(1)-2g(2))
end
function cubw(s)
    s==1 ? (-4.5,55.5,14.5,-1.5)./64 : (-1.5,14.5,55.5,-4.5)./64
end
function icub(V,x,y,z,sx,sy,sz)
    u=cubw(sz);v=cubw(sy);w=cubw(sx); vox=0.0
    for k in 0:3
        q=0.0
        for j in 0:3
            r=0.0
            for i in 0:3
                r+=u[i+1]*lc(V,x+k-2+sx,y+j-2+sy,z+i-2+sz)
            end
            q+=v[j+1]*r
        end
        vox+=w[k+1]*q
    end
    vox
end
# literal serial port: mg_cubic::prolong_bnd + interp_O7_fluxcorr::interp_coarse_fine ; u,V padded Float64 arrays (modified: u)
function oracle_fill!(u, V, n, off)
    nx,ny,nz = n; ox,oy,oz = off
    for i in -2:nx÷2+1, j in -2:ny÷2+1, k in -2:nz÷2+1
        (0<=i<nx÷2 && 0<=j<ny÷2 && 0<=k<nz÷2) && continue
        i2=2i;j2=2j;k2=2k
        for (sx,sy,sz) in Iterators.product(0:1,0:1,0:1)
            sc!(u,i2+sx,j2+sy,k2+sz, icub(V,i+ox,j+oy,k+oz,sx,sy,sz))
        end
    end
    (ox==0&&oy==0&&oz==0) && return
    ffac=180/222
    for ix in -1:nx, iy in -1:ny, iz in -1:nz
        (ix==-1||ix==nx||iy==-1||iy==ny||iz==-1||iz==nz) || continue
        ixt=trunc(Int,0.5*ix)+ox; iyt=trunc(Int,0.5*iy)+oy; izt=trunc(Int,0.5*iz)+oz
        ix==-1 && (ixt=ox-1); iy==-1 && (iyt=oy-1); iz==-1 && (izt=oz-1)
        # generic face handler: d normal, side, n0 = normal index of first ghost
        function face(d, side, n0, a0, b0, nt, at, bt)
            Wp = (-0.25, 0.25)
            G(nn,a,b) = d==1 ? lc(u,nn,a,b) : d==2 ? lc(u,a,nn,b) : lc(u,a,b,nn)
            S!(nn,a,b,v) = d==1 ? sc!(u,nn,a,b,v) : d==2 ? sc!(u,a,nn,b,v) : sc!(u,a,b,nn,v)
            C(nn,a,b) = d==1 ? lc(V,nn,a,b) : d==2 ? lc(V,a,nn,b) : lc(V,a,b,nn)
            for j in 0:1, k in 0:1
                uh=zeros(3)
                for p in 0:2
                    pl = side<0 ? nt+p-2 : nt+p
                    us=[interp6([C(pl,at+t,bt+q) for t in -3:3], Wp[j+1]) for q in -3:3]
                    uh[p+1]=interp6(us, Wp[k+1])
                end
                a=a0+j;b=b0+k
                if side<0
                    f=(G(n0+1,a,b),G(n0+2,a,b),G(n0+3,a,b),G(n0+4,a,b))
                    S!(n0,a,b,i6l(uh...,f...)); S!(n0-1,a,b,i6ll(uh...,f...)); S!(n0-2,a,b,i6lll(uh...,f...))
                else
                    f=(G(n0-4,a,b),G(n0-3,a,b),G(n0-2,a,b),G(n0-1,a,b))
                    S!(n0,a,b,i6r(f...,uh...)); S!(n0+1,a,b,i6rr(f...,uh...)); S!(n0+2,a,b,i6rrr(f...,uh...))
                end
            end
            fine=0.0
            for j in 0:1,k in 0:1
                a=a0+j;b=b0+k
                nn = side<0 ? n0+1 : n0
                fine += d==1 ? fl(1,side,u,nn,a,b) : d==2 ? fl(2,side,u,a,nn,b) : fl(3,side,u,a,b,nn)
            end
            fine/=4
            nnc = side<0 ? nt+1 : nt
            coarse = (d==1 ? fl(1,side,V,nnc,at,bt) : d==2 ? fl(2,side,V,at,nnc,bt) : fl(3,side,V,at,bt,nnc))/2
            df=coarse-fine
            for j in 0:1,k in 0:1
                a=a0+j;b=b0+k
                for l in 0:2
                    nn = side<0 ? n0-l : n0+l
                    S!(nn,a,b,G(nn,a,b)+ffac*df)
                end
            end
        end
        if ix==-1 && iy%2==0 && iz%2==0; face(1,-1,ix,iy,iz,ixt,iyt,izt); end
        if ix==nx && iy%2==0 && iz%2==0; face(1,+1,ix,iy,iz,ixt,iyt,izt); end
        if iy==-1 && ix%2==0 && iz%2==0; face(2,-1,iy,ix,iz,iyt,ixt,izt); end
        if iy==ny && ix%2==0 && iz%2==0; face(2,+1,iy,ix,iz,iyt,ixt,izt); end
        if iz==-1 && ix%2==0 && iy%2==0; face(3,-1,iz,ix,iy,izt,ixt,iyt); end
        if iz==nz && ix%2==0 && iy%2==0; face(3,+1,iz,ix,iy,izt,ixt,iyt); end
    end
end
# classes of ghost cells: 1 = exactly one coordinate outside (used by the stencil), 2 = edges, 3 = corners; layer 1..4 = depth
function ghost_class(n)
    nx,ny,nz=n
    cls = zeros(Int8, nz+2NB, ny+2NB, nx+2NB); lay = zeros(Int8, nz+2NB, ny+2NB, nx+2NB)
    for i in -NB:nx+NB-1, j in -NB:ny+NB-1, k in -NB:nz+NB-1
        o = (i<0||i>=nx)+(j<0||j>=ny)+(k<0||k>=nz)
        cls[k+NB+1,j+NB+1,i+NB+1]=o
        dep(x,nn)= x<0 ? -x : (x>=nn ? x-nn+1 : 0)
        lay[k+NB+1,j+NB+1,i+NB+1]=max(dep(i,nx),dep(j,ny),dep(k,nz))
    end
    cls, lay
end
relrms(a,b) = sqrt(sum(abs2, a.-b)/max(length(a),1)) / sqrt(sum(abs2, b)/max(length(b),1))
