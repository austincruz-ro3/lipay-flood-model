import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Cellular-automaton twin of the LISFLOOD-FP runs: same forcing, infiltration and canteen outlet off. Usage: python lfca.py rain|s2.5
import sys,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *
case=sys.argv[1]
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='measured' if case=='rain' else 'two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); P['canteen_drain_k_per_h']=0.0
fn=None
if case!='rain': fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=float(case[1:])),t_ref,t_end)
run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); zero=np.zeros(c.z.shape)
r=run(gauge=gauge,t_end=t_end,surge_fn=fn,infil=(zero,zero,zero),**P)
pickle.dump(dict(h_max=r.h_max,v_max=r.v_max,hazard_max=r.hazard_max,vol=dict(r.volumes),t=np.asarray(r.t),q_surge=np.asarray(r.q_surge),storage=np.asarray(r.storage),mass=r.mass_error_pct),
            open(f'{ROOT}/out/lfca_{case}.pkl','wb'))
print(case,{k:round(float(v),1) for k,v in r.volumes.items()},round(float(r.h_max[c.domain].max()),3))
