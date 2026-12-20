import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *
OUT=ROOT+'/out'
# usage: python3 extra.py [sea|rain]   sea: survey's first canteen geometry; rain: measured canteen section
which=sys.argv[1] if len(sys.argv)>1 else 'all'
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); gauge=g['pick_gauge'](c)
def full(r): return {k:np.asarray(getattr(r,k)) for k in ('t','q_out','storage','q_surge','surge_level')}|{'q_gates':{k:np.asarray(v) for k,v in r.q_gates.items()},'vol':r.volumes,'h_max':r.h_max,'hazard_max':r.hazard_max,'v_max':r.v_max}
run=g['make_runner'](c,rain_fn,g['Params']())
if which in ('all','sea'):
    fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift),t_ref,t_end)
    pickle.dump(full(run(gauge=gauge,t_end=t_end,surge_fn=fn,**P)),open(f'{OUT}/s25_fence_full.pkl','wb')); print('full saved',flush=True)
if which=='sea': sys.exit()
g=load_engine(); c,z0,shift=surveyed_campus(g); fitted_tide(g); rain_fn,t_end,t_ref=storm(g); P=params(g); gauge=g['pick_gauge'](c)
run=g['make_runner'](c,rain_fn,g['Params']())
pickle.dump(full(run(gauge=gauge,t_end=t_end,**P)),open(f'{OUT}/rain_full.pkl','wb')); print('rain full saved',flush=True)
c2=c; m=c.masks['gate2']; c2.crest['W']=np.where(m&np.isfinite(c.crest['W']),c.z+0.5,c.crest['W'])
run2=g['make_runner'](c2,rain_fn,g['Params']())
pickle.dump(full(run2(gauge=gauge,t_end=t_end,**P)),open(f'{OUT}/rain_gate2_blocked.pkl','wb')); print('blocked saved',flush=True)
