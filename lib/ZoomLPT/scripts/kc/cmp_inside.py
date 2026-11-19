#!/usr/bin/env python3
# inside-IC identity across kc: max |dx|, |dp| of the tier-0 particles of two ics.h5 relative to the rms displacement.  python3 -I cmp_inside.py tagA tagB
import sys, h5py, numpy as np
R='/zpool/nvme/data/tabel_scratch/deepzoom/kc'; a=h5py.File(f'{R}/{sys.argv[1]}/ics.h5'); b=h5py.File(f'{R}/{sys.argv[2]}/ics.h5')
lv=a['level'][...]; 
for j in np.unique(lv):
    m=lv==j; qa=a['qrel'][...][m]; xa=a['xrel'][...][m]; xb=b['xrel'][...][m]; pa=a['p'][...][m]; pb=b['p'][...][m]
    s=np.sqrt(((xa-qa)**2).sum(1).mean()); print(f'tier {j}: N {m.sum()} rms disp {s:.3e}  max|dx|/rms {np.abs(xa-xb).max()/s:.2e}  rms|dx|/rms {np.sqrt(((xa-xb)**2).sum(1).mean())/s:.2e}  max|dp|/rms|p| {np.abs(pa-pb).max()/np.sqrt((pa**2).sum(1).mean()):.2e}')
