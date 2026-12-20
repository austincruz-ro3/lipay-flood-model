import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Do the flume scores depend on the canteen geometry? Replicate runs 1 and 3 with the refit parameters, both geometries.
import sys,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
OUT=ROOT+'/out'; res={}
def nse(o,s): return 1-np.sum((o-s)**2)/np.sum((o-o.mean())**2)
for geo in ('two_step','measured'):
    g=load_engine(); c,z0,shift=surveyed_campus(g,canteen=geo); P=dict(g['FROZEN_PARAMS']); P.update(REFIT)
    out={}
    for i in (1,3):
        b=g['assign_gauges'](c,g['load_bench_csv'](f'{OUT}/rep{i}.csv'))
        r=g['make_runner'](c,g['hyetograph_from_inflow'](b,c=c),g['Params']())(t_end=12*9.747*60+60,gauge=g['gauge_list'](b),**P)
        for n,(t,y) in g['scored_series'](b).items():
            if n in ('q_total','depth_canteen'):
                sim=np.interp(t,r.t,g['sim_series'](r,n,b)); out[f'rep{i}_{n}']=dict(nse=float(nse(y,sim)),peak_sim=float(sim.max()),peak_obs=float(y.max()))
    res[geo]=out; print(geo,{k:round(v['nse'],4) for k,v in out.items()},flush=True)
json.dump(res,open(f'{OUT}/flumecheck.json','w'),indent=1)
