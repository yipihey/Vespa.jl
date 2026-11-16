import numpy as np, h5py, json, tomllib
D='/zpool/nvme/data/tabel_scratch/deepzoom/p14/'
cfg=tomllib.load(open(D+'prep/run.toml','rb')); RL=cfg['R_L']; Rf=cfg['R_f']
ics=h5py.File(D+'prep/ics.h5','r'); qi=np.array(ics['qrel'],dtype=np.float64); V=np.array(ics['V'])
QC=np.array(cfg['target_centre'])-np.array(ics.attrs['q_ref'])
tier=np.array(h5py.File(cfg['tiers'],'r')['tier'])
q=qi-QC; rq=np.linalg.norm(q,axis=1)
print('R_L %.4f kpc/h, R_f %.3f kpc/h = %.3f R_L'%(RL*1e3,Rf*1e3,Rf/RL), 'n',len(q), 'tier counts',np.bincount(tier))
A=json.load(open(D+'analysisB1/p14_analysis.json'))
out={}
for z in (14,12,10):
    a=A['snapshots']['snap_z%03d.h5'%z]; c=np.array(a['centre']); R200=a['R200m']
    h=h5py.File(D+'prep/runB1/snap_z%03d.h5'%z,'r'); x=np.array(h['xrel'],dtype=np.float64); ids=np.array(h['ids'])
    assert (ids==np.arange(len(ids))).all()
    d=np.linalg.norm(x-c,axis=1)
    print('z=%d R200 %.3f kpc/h'%(z,R200*1e3))
    for f in (1,2,3,4):
        m=d<f*R200
        rr=rq[m]
        print('  within %dR200: N=%d, Lagrangian |q| max %.3f kpc/h = %.3f R_L (p99.9 %.3f, p99 %.3f) ; tier>=1: %d'%(f,m.sum(),rr.max()*1e3,rr.max()/RL,np.percentile(rr,99.9)/RL,np.percentile(rr,99)/RL,(tier[m]>=1).sum()))
    co=(tier>=1)&(d<R200)
    if co.sum():
        print('  coarse in R200: %d, their |q|: min %.3f R_L, median %.3f, max %.3f; tiers %s'%(co.sum(),rq[co].min()/RL,np.median(rq[co])/RL,rq[co].max()/RL,np.bincount(tier[co])))
    co2=(tier>=1)&(d<3*R200)
    if co2.sum(): print('  coarse in 3R200: %d |q| min %.3f R_L'%(co2.sum(),rq[co2].min()/RL))
    # nearest coarse
    dc=d[tier>=1]; print('  nearest coarse %.3f R200'%(dc.min()/R200), 'tier>=1 |q| min overall %.3f R_L'%(rq[tier>=1].min()/RL))
    out[z]=dict(c=c.tolist(),R200=R200)
