import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# measured canteen cross-section (team, 20 Dec 2026), applied to the surveyed campus:
#   strip floor 8 in below the ledge lip (ledge and court as surveyed; the court lies about 4 in below the lip),
#   the canteen's normal floor 7.8 in above the strip floor along the west half of the strip (open floor; the east half is a room wall),
#   and the passage at the strip's west end at the same floor level.
# usage: python3 canteen_geom2.py <group>   (group a: design storms; group b: 6 Nov 2025 downpours and an outlet test)
import sys,json,pickle,numpy as np,pandas as pd
sys.path.insert(0,ROOT); from lib2 import *
exec(open(ROOT+'/field_hindcast.py').read().split("g0=load_engine()")[0])
OUT=ROOT+'/out'; IN=0.0254; B0=7200
# the measured section is applied by lib.surveyed_campus / lib2.surveyed_campus_k (measured_canteen)
def one(name,kind,X=None,T=None,k=None,tail=0.0):
    g=load_engine(); c,z0,shift=surveyed_campus_k(g); fitted_tide(g)
    if tail:
        west=c.masks['gates'].copy(); west[:,5:]=False; c.z[west]+=tail
    if kind=='burst': rain_fn,t_end=series_fn(R['era5'],(B0+1800,B0+3600,X))
    else: g['RUN']['rain']['return_period_yr']=T; rain_fn,t_end,_=storm(g)
    P=params(g) if k is None else params(g,canteen_drain_k_per_h=k)
    run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); r=run(gauge=gauge,t_end=t_end,**P)
    hm=np.array(r.h_max); floor=np.zeros_like(hm,bool); floor[1:9,36:45]=True
    hall=np.zeros_like(hm,bool); hall[44:47,1:19]=True; court=np.zeros_like(hm,bool); court[47:54,0:20]=True; nb=~c.masks['building']
    out=dict(name=name,canteen=float(hm[9,35]),canteen_floor_max=float(hm[floor].max()),field_max=float(np.nanmax(hm)),
             hallway=float(hm[hall&nb].max()),courtyard_max=float(hm[court&nb].max()),courtyard_p90=float(np.percentile(hm[court&nb],90)),
             lip_minus_floor=float(c.z[10,35]-c.z[9,35]),floor_minus_strip=float(c.z[8,40]-c.z[9,40]))
    pickle.dump(hm,open(f"{OUT}/cg2_{name}.pkl",'wb')); print(out,flush=True); return out
grp=sys.argv[1]
if grp=='a': res=[one(f'T{T}','design',T=T) for T in (2,5,10,25,50,100,200)]
else:
    res=[one(f'burst{X}','burst',X=X) for X in (30,40,45,50,60)]
    res.append(one('burst45_tail010','burst',X=45,tail=0.10))
    res.append(one('T25_outlet24Ls','design',T=25,k=22.18))
json.dump(res,open(f'{OUT}/canteen_geom2_{grp}.json','w'),indent=1)
