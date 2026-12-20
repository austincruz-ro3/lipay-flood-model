import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Overtopping volume law (Proposition 5) as a function of surge height for present sea level and +0.2 / +0.5 m sea-level rise
import sys,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
ep=g['east_perimeter_cells'](c); sea=[]
for d in 'NSEW':
    cr=c.crest[d]; fin=c.domain&np.isfinite(cr)&ep&~c.masks['gates']; sea+=list(cr[fin])
sea=np.array(sea); dx=c.dx; Cw=1.7
S_=np.round(np.arange(1.2,3.01,0.05),2); out={}
for dz in (0.0,0.2,0.5):
    for S in S_:
        fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,G=0.76-dz,S=float(S)),t_ref,t_end)
        ts=np.arange(0,t_end,5.0); zs=np.array([fn(t) for t in ts]); i=np.argmax(zs)
        a=-(zs[i+12]-2*zs[i]+zs[i-12])/(60.0**2)/2
        for wall in (0,1):
            hp=np.maximum(zs[i]-(sea+(0.4 if wall else 0)),0)
            out[f'{dz}_{S}_{wall}']=float((3*np.pi/8)*Cw*dx*np.sum(hp**2)/np.sqrt(a))
    print(dz,flush=True)
json.dump(dict(S=S_.tolist(),V=out),open('out/slrlaw.json','w'))
