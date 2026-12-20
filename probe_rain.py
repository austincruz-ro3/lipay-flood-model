import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# rain-only runs with depth snapshots for 2- to 100-year storms (canteen-strip storage law) and the 2.5 m surge (fill law)
import sys,pickle,numpy as np,time
sys.path.insert(0,ROOT); from lib2 import *
OUT=ROOT+'/out'; T0=time.time(); res={}
# usage: python3 probe_rain.py [all|rain]   rain: measured canteen section; the 2.5 m surge: survey's first canteen geometry
which=sys.argv[1] if len(sys.argv)>1 else 'all'
for T in (2,10,25,100):
    g=probe_engine(); c,z0,shift=surveyed_campus_k(g); fitted_tide(g)
    g['RUN']['rain']['return_period_yr']=T; rain_fn,t_end,t_ref=storm(g)
    P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
    r=run(gauge=gauge,t_end=t_end,**P)
    S=g['_SNAP']; tt=np.array([s[0] for s in S]); H=np.array([s[1] for s in S])
    rr=np.array([rain_fn(t) for t in tt])
    res[T]=dict(t=tt,H=H,rain=rr,h_max=r.h_max,volumes=dict(r.volumes))
    print('T',T,round(time.time()-T0),H.shape,flush=True)
pickle.dump(res,open(f'{OUT}/probe_rain.pkl','wb'))
pickle.dump(dict(z=c.z,masks=c.masks,domain=c.domain,dx=c.dx),open(f'{OUT}/geom_surveyed.pkl','wb'))
if which=='rain': sys.exit()
g=probe_engine(); c,z0,shift=surveyed_campus_k(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=2.5),t_ref,t_end)
r=run(gauge=gauge,t_end=t_end,surge_fn=fn,**P)
S=g['_SNAP']; tt=np.array([s[0] for s in S]); H=np.array([s[1] for s in S])
pickle.dump(dict(t=tt,H=H,sea=np.array([fn(t) for t in tt]),q_surge=np.asarray(r.q_surge),t_r=np.asarray(r.t),volumes=dict(r.volumes)),open(f'{OUT}/probe_s25.pkl','wb'))
print('surge done',round(time.time()-T0),flush=True)
