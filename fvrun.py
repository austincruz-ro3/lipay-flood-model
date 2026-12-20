import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *; import fv
case=sys.argv[1]; OUT=ROOT+'/out'
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='measured' if case=='rain' else 'two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g); P['horton_scale']=0.0
rw=c.rain_w.copy(); rw[c.masks['canteen']]*=P['canteen_catch_mult']; rw*=c.rain_w.sum()/rw.sum()
dk=np.where(c.masks['canteen'],P['canteen_drain_k_per_h']/3600.0,0.0)
ep=g['east_perimeter_cells'](c)
sea_fn=None
if case.startswith('s'):
    S=float(case[1:]); sea_fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=S),t_ref,t_end)
T0=time.time()
if sys.argv[2]=='fv':
    r=fv.run(c.z,c.n_map*P['n_scale'],c.domain,c.crest,c.dx,t_end,rain_fn=rain_fn,rain_w=rw,sea_fn=sea_fn,sea_cells=ep if sea_fn else None,cw=P['cw_weir'],z_tail=c.z_road,drain_k=dk)
    out={k:r[k] for k in ('h_max','v_max','hazard_max','fr_max','V_sea','V_out','V_rain','mass_err_pct','steps')}
else:
    run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
    zero=np.zeros(c.z.shape)
    r=run(gauge=gauge,t_end=t_end,surge_fn=sea_fn,infil=(zero,zero,zero),**P)
    out={'h_max':r.h_max,'v_max':r.v_max,'hazard_max':r.hazard_max,'V_sea':r.volumes.get('surge_in',0),'V_out':r.volumes['out'],'V_rain':r.volumes['rain'],'mass_err_pct':r.mass_error_pct,
         'ux':r.ux_peak,'uy':r.uy_peak}
out['secs']=time.time()-T0
pickle.dump(out,open(f'{OUT}/cmp_{case}_{sys.argv[2]}.pkl','wb')); print('done',case,sys.argv[2],round(out['secs']),out['V_sea'],out['mass_err_pct'],flush=True)
