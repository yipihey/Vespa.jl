import pandas as pd, numpy as np
A=pd.read_csv('fd_L27.csv'); B=pd.read_csv('fd_L28.csv')
for col in ['ainward','aplain']:
    a=A.pivot(index='r_mid',columns='config',values=col); b=B.pivot(index='r_mid',columns='config',values=col)
    o=pd.DataFrame({'tot27':a.total,'tot28':b.total,'rel_%':100*(b.total/a.total-1)})
    o['self27']=a.self; o['dself']=b.self-a.self
    for k in ['shell','ext','hole']: o['d'+k]=(b[k]-b['self'])-(a[k]-a['self'])
    o['dsum']=o[['dself','dshell','dext','dhole']].sum(1)
    pd.set_option('display.width',220); print(col); print(o.round(6).to_string())
