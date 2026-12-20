import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# two sensitivity tests prompted by the 6 November 2025 photos:
#  (1) tailwater: the west road was ponded, so the west gates may not drain freely -> raise the gate cells (outfall level)
#  (2) ledge geometry: the canteen water came close to the ledge top at about 8 in -> one 8-in step (ledge not raised above ground)
import sys,json,pickle,numpy as np,pandas as pd,time
sys.path.insert(0,ROOT); from lib2 import *
exec(open(ROOT+'/field_hindcast.py').read().split("g0=load_engine()")[0])   # reuse series_fn and the rain table
OUT=ROOT+'/out'; IN=0.0254
B0=7200
hall=np.zeros((60,100),bool); hall[44:47,1:19]=True
court=np.zeros((60,100),bool); court[47:54,0:20]=True
def one(name,kind,raise_gates=0.0,single_step=False,T=None):
    g=load_engine(); c,z0,shift=surveyed_campus_k(g,canteen='two_step'); fitted_tide(g)
    if single_step: c.z[c.masks['ledge']]-=8*IN
    if raise_gates:
        west=c.masks['gates'].copy(); west[:,5:]=False; c.z[west]+=raise_gates
    if kind=='burst': rain_fn,t_end=series_fn(R['era5'],(B0+1800,B0+3600,40))
    else:
        g['RUN']['rain']['return_period_yr']=T; rain_fn,t_end,_=storm(g)
    run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); r=run(gauge=gauge,t_end=t_end,**params(g))
    hm=np.array(r.h_max); m=~c.masks['building']
    out=dict(name=name,canteen=float(hm[9,35]),hallway=float(hm[hall&m].max()),courtyard_max=float(hm[court&m].max()),
             courtyard_p90=float(np.percentile(hm[court&m],90)),field_max=float(np.nanmax(hm)),hazard_max=None)
    pickle.dump(hm,open(f"{OUT}/fsens_{name.replace(' ','_').replace(',','').replace('+','p')}.pkl",'wb'))
    print(out,flush=True); return out
res=[]
res.append(one('burst40, west gates +0.10 m','burst',raise_gates=0.10))
res.append(one('burst40, west gates +0.20 m','burst',raise_gates=0.20))
res.append(one('burst40, single 8-in step','burst',single_step=True))
for T in (2,25,100): res.append(one(f'T{T} design, single 8-in step','design',single_step=True,T=T))
json.dump(res,open(f'{OUT}/field_sens.json','w'),indent=1)
