import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Arrival times in LISFLOOD-FP (from 60-s snapshots) against the cellular automaton (2.5 m surge)
import json,glob,pickle,numpy as np,sys; sys.path.insert(0,ROOT); import figs
from scipy import ndimage as ndi
ev=figs.ev; dom=figs.dom; M=figs.M; R=ROOT+'/lf/s2.5'
G=json.load(open(f'{R}/gauges.json')); Q=np.loadtxt(f'{R}/out/res.discharge',skiprows=3)
sg=np.array([x['out_sign'] for x in G]); sea=np.array([x['kind']=='sea' for x in G])
qin=-(Q[:,1:]*sg)[:,sea].sum(1); t0=float(Q[np.argmax(qin>1e-3),0])
fs=sorted(glob.glob(f'{R}/out/res-*.wd')); arr={k:np.full((60,100),-1.0) for k in ('t15','t50')}
for k,f in enumerate(fs):
    h=np.nan_to_num(np.loadtxt(f,skiprows=6))[1:61,1:101]; t=60.0*k
    for key,thr in (('t15',0.15),('t50',0.50)): arr[key]=np.where((arr[key]<0)&(h>thr),t,arr[key])
D=pickle.load(open(ROOT+'/out/arr_cmp.pkl','rb')); ca=D['ca']; ct0=D['ca_t0']
lab,nb=ndi.label(M['building']); cent=ndi.center_of_mass(M['building'],lab,range(1,nb+1))
big=[i for i in range(nb) if (lab==i+1).sum()>=25]; order=sorted(big,key=lambda i:(round(cent[i][1]/20),cent[i][0]))
def rings(A,t0):
    out=[]
    for o in order:
        ring=ndi.binary_dilation(lab==o+1,iterations=1)&dom&~M['building']; r=[]
        for key in ('t15','t50'):
            tt=A[key][ring]; tt=np.where(tt<0,np.inf,tt); med=np.median(tt); r.append(None if not np.isfinite(med) else (med-t0)/60)
        out.append(r)
    return out
rl=rings(arr,t0); rc=rings(ca,ct0)
d15=[a[0]-b[0] for a,b in zip(rl,rc)]; d50=[a[1]-b[1] for a,b in zip(rl,rc) if a[1] is not None and b[1] is not None]
res=dict(t0_lf=t0/60,t0_ca=ct0/60,d15=[min(d15),float(np.median(d15)),max(d15)],d50=[min(d50),float(np.median(d50)),max(d50)],
         east50_lf=[min(r[1] for r in rl[10:] if r[1] is not None),max(r[1] for r in rl[10:] if r[1] is not None)],
         reach50_agree=float(((arr['t50'][ev]>=0)==(ca['t50'][ev]>=0)).mean()*100),note='LISFLOOD-FP times from 60-s snapshots')
json.dump(res,open(ROOT+'/out/lfarr.json','w'),indent=1); print(res)
print([[None if v is None else round(v,1) for v in r] for r in rl])
