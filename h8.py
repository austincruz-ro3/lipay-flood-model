import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *
OUT=ROOT+'/out'
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); fitted_tide(g)
g['RUN']['rain']['window_min']=720.0
rain_fn,t_end,t_ref=storm(g); P=params(g); gauge=g['pick_gauge'](c)
run=g['make_runner'](c,rain_fn,g['Params']())
for off in [float(x) for x in sys.argv[1:]]:
    fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,offset_min=off),t_ref,t_end)
    r=run(gauge=gauge,t_end=t_end,surge_fn=fn,**P)
    pickle.dump({'h_max':r.h_max,'hazard_max':r.hazard_max,'v_max':r.v_max,'vol':r.volumes},open(f'{OUT}/h8w_{int(off)}.pkl','wb')); print('saved',off,flush=True)
