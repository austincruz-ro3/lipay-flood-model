import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Time of arrival: compare the cellular automaton with the full shallow-water solver (from fvarr.py)
import pickle,json,numpy as np,sys; sys.path.insert(0,ROOT); import figs
from scipy import ndimage as ndi
D=pickle.load(open(ROOT+'/out/arr_cmp.pkl','rb')); dom=figs.dom; M=figs.M; ev=figs.ev
lab,nb=ndi.label(M['building']); cent=ndi.center_of_mass(M['building'],lab,range(1,nb+1))
big=[i for i in range(nb) if (lab==i+1).sum()>=25]; order=sorted(big,key=lambda i:(round(cent[i][1]/20),cent[i][0]))
def ring_times(arr,t0):
    out=[]
    for k,o in enumerate(order):
        ring=ndi.binary_dilation(lab==o+1,iterations=1)&dom&~M['building']; r=[]
        for key in ('t15','t50'):
            tt=arr[key][ring]; tt=np.where(tt<0,np.inf,tt); med=np.median(tt); r.append(None if not np.isfinite(med) else (med-t0)/60)
        out.append([k+1]+r)
    return out
res={}
for m in ('ca','fv'):
    A=D[m]; t0=D[f'{m}_t0']
    res[m]=dict(t0_min=t0/60,rings=ring_times(A,t0),frac15_10=float(((A['t15'][ev]>=t0)&(A['t15'][ev]<=t0+600)).mean()*100),
                frac50_30=float(((A['t50'][ev]>=t0)&(A['t50'][ev]<=t0+1800)).mean()*100),frac50_60=float(((A['t50'][ev]>=t0)&(A['t50'][ev]<=t0+3600)).mean()*100),
                never50=float((A['t50'][ev]<0).mean()*100))
for key in ('t15','t50'):
    a=D['ca'][key][ev]; b=D['fv'][key][ev]; both=(a>=D['ca_t0'])&(b>=D['fv_t0'])
    da=(a[both]-D['ca_t0'])/60; db=(b[both]-D['fv_t0'])/60
    res[key]=dict(n=int(both.sum()),mad=float(np.median(np.abs(da-db))),bias=float(np.median(db-da)),r=float(np.corrcoef(da,db)[0,1]),
                  agree_reach=float(((a>=0)==(b>=0)).mean()*100))
rc=[(x[1],y[1],x[2],y[2]) for x,y in zip(res['ca']['rings'],res['fv']['rings'])]
d15=[b-a for a,b,_,_ in rc]; d50=[d-c for _,_,c,d in rc if c is not None and d is not None]
res['ring_diff']=dict(d15=[min(d15),float(np.median(d15)),max(d15)],d50=[min(d50),float(np.median(d50)),max(d50)] if d50 else None)
json.dump(res,open(ROOT+'/out/arr_cmp.json','w'),indent=1)
print(json.dumps({k:v for k,v in res.items() if k not in ('ca','fv')},indent=1))
for m in ('ca','fv'): print(m,{k:v for k,v in res[m].items() if k!='rings'}); print([ [round(v,1) if v is not None else None for v in r[1:]] for r in res[m]['rings']])
