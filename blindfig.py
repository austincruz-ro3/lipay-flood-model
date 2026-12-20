import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
o=pickle.load(open(ROOT+'/out/rep_blind.pkl','rb'))
cols={1:'#1d4ed8',2:'#c2410c',3:'#15803d'}
fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))
keys=[k for k in o]; tot=[k for k in keys if 'total' in k[1]]; dep=[k for k in keys if 'depth' in k[1] or 'canteen' in k[1]]
res={}
for a,sel,yl,tt in ((ax[0],'q_total','Discharge (m³/s, prototype)','(a) Total outflow from the campus'),(ax[1],None,'Depth (m, prototype)','(b) Water depth in the canteen strip')):
    for i in (1,2,3):
        k=[x for x in keys if x[0]==i and ((sel and x[1]==sel) or (not sel and ('depth' in x[1] or 'canteen' in x[1])))][0]
        t,y,tt_,sim,n,kg=o[k]; res[f'{i}_{k[1]}']=(n,kg)
        a.plot(np.asarray(tt_)/60,sim,color=cols[i],lw=1.3); a.plot(np.asarray(t)/60,y,'o',color=cols[i],ms=2.6,label=f'Run {i}: NSE {n:.3f}, KGE {kg:.3f}')
    a.set_xlabel('Time (min, prototype)'); a.set_ylabel(yl); a.set_title(tt,loc='left'); a.legend(frameon=False,fontsize=6.5); a.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(ROOT+'/fig/F_blind.png'); json.dump({k:list(v) for k,v in res.items()},open(ROOT+'/out/blind.json','w')); print(res)
