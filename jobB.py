import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,json,numpy as np
sys.path.insert(0,ROOT); from lib2 import *
OUT=ROOT+'/out'; T0=time.time()
# usage: python3 jobB.py [all|rain]   rain only: measured canteen section; 2.5 m surge: survey's first canteen geometry
which=sys.argv[1] if len(sys.argv)>1 else 'all'
g=fine_engine(); c,z0,shift=surveyed_campus_k(g,k=2,csv=f'{OUT}/lipay_landuse_120x200.csv'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
print('fine grid',c.z.shape,c.dx,'shift',shift,flush=True)
P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
base=run(gauge=gauge,t_end=t_end,**P)
scen=g['build_scenarios'](c,base,None); ev=g['evaluation_mask'](c,scen); A=c.dx**2
def stat(r): return dict(sea=float(r.volumes.get('surge_in',0)),depth=float(r.h_max[ev].max()),inund=float((r.h_max[ev]>0.01).sum()*A),haz=float((r.hazard_max[ev]>0.5).sum()*A),
                         peakhaz=float(r.hazard_max[ev].max()),speed=float(r.v_max[ev].max()),vol=float(r.h_max[ev].sum()*A),mean=float(r.h_max[ev].mean()),mass=float(r.mass_error_pct))
res={'rain':stat(base)}; print('rain',res['rain'],round(time.time()-T0),flush=True)
pickle.dump({'h_max':base.h_max,'hazard_max':base.hazard_max,'ev':ev},open(f'{OUT}/fine_rain.pkl','wb'))
if which=='rain':
    old=json.load(open(f'{OUT}/finegrid.json')); old['rain']=res['rain']; json.dump(old,open(f'{OUT}/finegrid.json','w'),indent=1); print('JOB B rain DONE',flush=True); sys.exit()
g=fine_engine(); c,z0,shift=surveyed_campus_k(g,k=2,csv=f'{OUT}/lipay_landuse_120x200.csv',canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
base2=run(gauge=gauge,t_end=t_end,**P); scen=g['build_scenarios'](c,base2,None); ev=g['evaluation_mask'](c,scen)
fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=2.5),t_ref,t_end)
r=run(gauge=gauge,t_end=t_end,surge_fn=fn,**P); res['s25']=stat(r); print('s25',res['s25'],round(time.time()-T0),flush=True)
pickle.dump({'h_max':r.h_max,'hazard_max':r.hazard_max,'ev':ev},open(f'{OUT}/fine_s25.pkl','wb'))
json.dump(res,open(f'{OUT}/finegrid.json','w'),indent=1); print('JOB B DONE',flush=True)
