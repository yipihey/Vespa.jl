# cmp_fd2.py: L28 files (comma list) vs L27 csv: per config (prefix stripped) mean ainward in r windows; ratio L28/L27 and repeat spread
import pandas as pd, numpy as np, sys
def load(fs):
    out={}
    for f in fs.split(','):
        d=pd.read_csv(f); d['cfg']=d.config.str.split('_',n=1).str[1]
        for (c,k),g in d.groupby(['cfg','config']): out.setdefault(c,[]).append(g.set_index('r_mid').ainward)
    return out
A=load(sys.argv[1]); B=load(sys.argv[2])
W=[(0.1,0.2),(0.2,0.5),(0.5,1.0),(1.0,2.4)]
def win(s,w): return s[(s.index>=w[0])&(s.index<w[1])].mean()
print('cfg            n28 n27 | '+' | '.join('%.1f-%.1f: v28  v27  d%%  rep28%%'%w for w in W))
for c in A:
    if c not in B: continue
    row=[]
    for w in W:
        v8=[win(s,w) for s in A[c]]; v7=[win(s,w) for s in B[c]]
        rep=100*(max(v8)-min(v8))/abs(np.mean(v8)) if len(v8)>1 else float('nan')
        row.append('%9.2e %9.2e %6.1f %5.1f'%(np.mean(v8),np.mean(v7),100*(np.mean(v8)/np.mean(v7)-1),rep))
    print('%-16s %d %d | '%(c,len(A[c]),len(B[c]))+' | '.join(row))
