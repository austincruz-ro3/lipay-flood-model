import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Does the measured canteen section change the sea results? 2.5 m surge, solid fence, both canteen geometries.
import sys,json,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *
OUT=ROOT+'/out'; res={}
for geo in ('measured','two_step'):
    g=load_engine(); c,z0,shift=surveyed_campus(g,canteen=geo); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
    P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
    base=run(gauge=gauge,t_end=t_end,**P) if geo=='measured' else None
    if geo=='measured':
        scen=g['build_scenarios'](c,base,None); ev=g['evaluation_mask'](c,scen)
    else:
        ev=pickle.load(open(f'{OUT}/geom.pkl','rb'))['ev']
    A=c.dx**2
    fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift),t_ref,t_end)
    r=run(gauge=gauge,t_end=t_end,surge_fn=fn,**P)
    res[geo]=dict(sea=float(r.volumes.get('surge_in',0)),depth=float(r.h_max[ev].max()),haz=float((r.hazard_max[ev]>0.5).sum()*A),
                  inund=float((r.h_max[ev]>0.01).sum()*A),mean=float(r.h_max[ev].mean()),peakhaz=float(r.hazard_max[ev].max()),out=float(r.volumes['out']))
    if geo=='measured': pickle.dump({'h_max':r.h_max,'hazard_max':r.hazard_max},open(f'{OUT}/s25_fence_measured.pkl','wb'))
    print(geo,res[geo],flush=True)
json.dump(res,open(f'{OUT}/seacheck.json','w'),indent=1)
