#!/usr/bin/env python3
# k_c convergence: compare M_200m(z), crossing, table l=1/l=2 amplitude and frame across the kc runs.   python3 -I analyze_kc.py [tags...]
import sys, os, numpy as np, h5py
R='/zpool/nvme/data/tabel_scratch/deepzoom/kc'; tags=sys.argv[1:] or ['k049','k098','k196','knone']
def cross(t):
    d=dict(l.split() for l in open(f'{R}/{t}/run/crossing.txt') if len(l.split())==2); return float(d['z']),float(d['M200_Msun'])
def trk(t):
    a=np.genfromtxt(f'{R}/{t}/run/halo_track.csv',delimiter=',',names=True); m=np.isfinite(a['M200_hMsun_V'])&(a['M200_hMsun_V']>0); return a['z'][m],a['M200_hMsun_V'][m]
def tab(t):
    f=h5py.File(f'{R}/{t}/table.h5'); A=f['far/alm'][...]; D=f['time/D'][...]
    amp=lambda l: np.sqrt((np.abs(A[:,l*l:(l+1)**2])**2).sum(1)); return D,amp(1),amp(2),f['frame/frame_accel'][...],f['frame/x_c'][...]
ref=tags[0]; zr,Mr=trk(ref); Dr,a1r,a2r,far_,xcr=tab(ref); zgrid=[40,30,25,22,20,18,17,16.5,16]
print('tag crossing_z M200(cross)'); [print(t,*cross(t)) for t in tags]
print('\nM200(z)/M200_ref(z)  (ref=%s)'%ref); print('z    '+' '.join(f'{t:>8}' for t in tags))
for z in zgrid:
    row=[]
    for t in tags:
        zt,Mt=trk(t); row.append(np.interp(-z,-zt,Mt)/np.interp(-z,-zr,Mr))
    print(f'{z:5.1f}',' '.join(f'{x:8.4f}' for x in row))
print('\ntable l=1, l=2 amplitude ratio to ref at D(idx) and |frame_accel| ratio, x_c(last) diff [Mpc/h]')
for t in tags:
    D,a1,a2,fa,xc=tab(t); print(t,'l1/ref',np.round((a1/a1r)[[0,8,16,24,31]],3),'l2/ref',np.round((a2/a2r)[[0,8,16,24,31]],3),
      '|fa|/ref',np.round((np.linalg.norm(fa,axis=1)/np.linalg.norm(far_,axis=1))[[0,16,31]],4),'dxc',np.linalg.norm(xc[-1]-xcr[-1]))
print('\nl1,l2 abs (ref) at D=',Dr[[0,16,31]], a1r[[0,16,31]], a2r[[0,16,31]])
