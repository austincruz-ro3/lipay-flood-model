import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
from scipy.stats import qmc
OUT=ROOT+'/out'
# usage: python3 glue.py [all|campus]   scoring against the flume runs as in Section 3.11 (survey's first canteen geometry);
# the accepted sets are then run through the 25-year storm on the measured canteen section ('campus' reuses glue_scores.json)
which=sys.argv[1] if len(sys.argv)>1 else 'all'
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step')
names=['n_scale','horton_scale','canteen_drain_k_per_h','canteen_catch_mult','cw_weir']
lo=np.array([0.30,0.10,2.0,3.5,1.5]); hi=np.array([0.60,0.35,5.0,5.5,1.9])
X=qmc.scale(qmc.Sobol(5,seed=7).random(40),lo,hi)
base=dict(g['FROZEN_PARAMS']); base.update(REFIT)
benches={i:g['assign_gauges'](c,g['load_bench_csv'](f'{OUT}/rep{i}.csv')) for i in (1,2,3)}
def nse(o,s): return 1-np.sum((o-s)**2)/np.sum((o-o.mean())**2)
res=[]
T0=time.time()
for k,x in enumerate(X if which=='all' else []):
    P=dict(base); P.update(dict(zip(names,x))); sc=[]
    for i in (1,3):
        b=benches[i]
        r=g['make_runner'](c,g['hyetograph_from_inflow'](b,c=c),g['Params']())(t_end=12*9.747*60+60,gauge=g['gauge_list'](b),**P)
        for n,(t,y) in g['scored_series'](b).items():
            if n in ('q_total','depth_canteen'): sc.append(nse(y,np.interp(t,r.t,g['sim_series'](r,n,b))))
    res.append(dict(x=x.tolist(),nse=sc,mean=float(np.mean(sc)),worst=float(np.min(sc)))); print(k,round(np.mean(sc),3),round(np.min(sc),3),round(time.time()-T0),flush=True)
if which=='all': json.dump(dict(names=names,res=res),open(f'{OUT}/glue_scores.json','w'))
else: res=json.load(open(f'{OUT}/glue_scores.json'))['res']
g=load_engine(); c,z0,shift=surveyed_campus(g)
# propagate the accepted sets through the 25-year rain-only storm
fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
acc=sorted([r for r in res if r['worst']>=0.90],key=lambda r:-r['mean'])[:12]
run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); fields=[]
for r_ in acc:
    P=dict(base); P.update(dict(zip(names,r_['x'])))
    rr=run(gauge=gauge,t_end=t_end,**P); fields.append(dict(h_max=rr.h_max,hazard_max=rr.hazard_max,mean=r_['mean'],x=r_['x'])); print('campus',len(fields),flush=True)
pickle.dump(fields,open(f'{OUT}/glue_fields.pkl','wb')); print('GLUE DONE',flush=True)
