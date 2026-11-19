#!/usr/bin/env python3
# M200m(z)/ref and crossing for diag28 variants.  python3 -I cmp_diag.py tag [tag...]   (tag 'k049' = kc reference; else diag28/<tag>)
import sys, numpy as np
B='/zpool/nvme/data/tabel_scratch/deepzoom'
P=lambda t: f'{B}/kc/{t}' if t=='k049' else f'{B}/diag28/{t}'
def cross(t):
    d=dict(l.split() for l in open(f'{P(t)}/run/crossing.txt') if len(l.split())==2); return float(d['z']),float(d['M200_Msun'])
def trk(t):
    a=np.genfromtxt(f'{P(t)}/run/halo_track.csv',delimiter=',',names=True); m=np.isfinite(a['M200_hMsun_V'])&(a['M200_hMsun_V']>0); return a['z'][m],a['M200_hMsun_V'][m]
tags=['k049']+sys.argv[1:]; zr,Mr=trk('k049'); zg=[40,30,25,22,20,18,17,16.5,16]
for t in tags:
    try: print(t,'crossing z %.3f  M200 %.4e'%cross(t))
    except Exception: print(t,'no crossing (run ended early)')
print('z     '+' '.join(f'{t:>9}' for t in tags[1:]))
for z in zg:
    try: print(f'{z:5.1f} '+' '.join('%9.4f'%(np.interp(-z,-trk(t)[0],trk(t)[1])/np.interp(-z,-zr,Mr)) for t in tags[1:]))
    except Exception: pass
