import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,json,numpy as np
sys.path.insert(0,ROOT); from lib2 import *
OUT=ROOT+'/out'
T0=time.time()
# usage: python3 jobA.py [all|rp]   arrival and sea-level rise: survey's first canteen geometry; return periods (rp): measured canteen section
which=sys.argv[1] if len(sys.argv)>1 else 'all'
def stat(r,ev,A): return dict(sea=float(r.volumes.get('surge_in',0)),depth=float(r.h_max[ev].max()),inund=float((r.h_max[ev]>0.01).sum()*A),haz=float((r.hazard_max[ev]>0.5).sum()*A),peakhaz=float(r.hazard_max[ev].max()))
# ---------- arrival times (patched engine), 2.5 m surge, solid fence
if which=='all':
  g=arrival_engine(); c,z0,shift=surveyed_campus_k(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
  P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
  fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=2.5),t_ref,t_end)
  r=run(gauge=gauge,t_end=t_end,surge_fn=fn,**P)
  pickle.dump(dict(arr={k:v.copy() for k,v in g['_ARR'].items()},t=np.asarray(r.t),q_surge=np.asarray(r.q_surge),storage=np.asarray(r.storage),h_max=r.h_max),open(f'{OUT}/arrival.pkl','wb')); print('arrival',round(time.time()-T0),flush=True)
  # ---------- sea-level rise
  g=load_engine(); c,z0,shift=surveyed_campus_k(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
  P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
  base=run(gauge=gauge,t_end=t_end,**P); scen=g['build_scenarios'](c,base,None); ev=g['evaluation_mask'](c,scen); A=c.dx**2
  out={}
  for dz,S in ((0.2,2.0),(0.2,2.5),(0.5,1.5),(0.5,2.0),(0.5,2.5)):
      fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,G=0.76-dz,S=S),t_ref,t_end)
      rs=g['run_scenarios'](c,run,{k:scen[k] for k in ('Baseline','Eastern Seawall')},gauge=gauge,t_end=t_end,surge_fn=fn,**P)
      out[f'{dz}_{S}']={k:stat(v,ev,A) for k,v in rs.items()}; print('slr',dz,S,{k:round(v['sea']) for k,v in out[f'{dz}_{S}'].items()},round(time.time()-T0),flush=True)
      json.dump(out,open(f'{OUT}/slr.json','w'),indent=1)
# ---------- return periods: 6-h window and full 24 h, measured canteen section
g=load_engine(); c,z0,shift=surveyed_campus_k(g); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
base=run(gauge=gauge,t_end=t_end,**P); scen=g['build_scenarios'](c,base,None); ev=g['evaluation_mask'](c,scen); A=c.dx**2
rp={}
for T in (2,5,10,25,50,100):
    for win in (360.0,None):
        g['RUN']['rain']['return_period_yr']=T; g['RUN']['rain']['window_min']=win
        rain_fn,t_end,t_ref=storm(g); run=g['make_runner'](c,rain_fn,g['Params']())
        r=run(gauge=gauge,t_end=t_end,**P); s=stat(r,ev,A); s['rain']=float(r.volumes['rain']); s['out']=float(r.volumes['out']); s['infil']=float(r.volumes['infiltrated'])
        rp[f'{T}_{"6h" if win else "24h"}']=s; print('rp',T,win,round(s['depth'],3),round(s['inund']),round(time.time()-T0),flush=True)
        json.dump(rp,open(f'{OUT}/rp.json','w'),indent=1)
print('JOB A DONE',flush=True)
