import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Time of arrival: cellular automaton against the full shallow-water solver (2.5 m surge, infiltration off in both)
import sys,time,pickle,json,numpy as np
sys.path.insert(0,ROOT); from lib2 import *; import fv
OUT=ROOT+'/out'; TH={'t15':0.15,'t50':0.50}
g=arrival_engine(); c,z0,shift=surveyed_campus_k(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); P['horton_scale']=0.0
fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=2.5),t_ref,t_end)
run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); zero=np.zeros(c.z.shape)
r=run(gauge=gauge,t_end=t_end,surge_fn=fn,infil=(zero,zero,zero),**P)
t=np.asarray(r.t); qs=np.asarray(r.q_surge); ca_t0=float(t[np.argmax(qs>0)])
ca={k:g['_ARR'][k].copy() for k in TH}; print('ca done',ca_t0,flush=True)
rw=c.rain_w.copy(); rw[c.masks['canteen']]*=P['canteen_catch_mult']; rw*=c.rain_w.sum()/rw.sum()
dk=np.where(c.masks['canteen'],P['canteen_drain_k_per_h']/3600.0,0.0); ep=g['east_perimeter_cells'](c)
f=fv.run(c.z,c.n_map*P['n_scale'],c.domain,c.crest,c.dx,t_end,rain_fn=rain_fn,rain_w=rw,sea_fn=fn,sea_cells=ep,cw=P['cw_weir'],z_tail=c.z_road,drain_k=dk,arrival=TH)
print('fv done',f['t_sea'],flush=True)
pickle.dump(dict(ca=ca,ca_t0=ca_t0,fv=f['arr'],fv_t0=f['t_sea']),open(f'{OUT}/arr_cmp.pkl','wb'))
