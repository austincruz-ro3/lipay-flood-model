import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# frozen predictions of the canteen law, then cellular-automaton runs that test them (new storms, larger outlets, no gutter)
import sys,json,time,pickle,numpy as np,datetime
sys.path.insert(0,ROOT); from lib2 import *
from canteen_law import peak_depth,V_of,ZF,ZS,GY,GX,z as zc,k as K0,A as CELL
from scipy.optimize import brentq
OUT=ROOT+'/out'; L=json.load(open(f'{OUT}/canteen_law.json')); Ac,a,b=L['Ac'],L['a'],L['b']
g0=load_engine(); ridf=g0['ridf_depth_mm']
ip=lambda T: float(ridf(T,10.0))/10*60/3.6e6   # peak 10-min intensity (m/s)
AF=float((ZF*0+1).sum()*CELL); CM=4.4442; Ac_nogutter=Ac-(CM-1.0)*AF
def kreq(T,target,Acc=Ac): return brentq(lambda kk: peak_depth(ip(T),Ac,a,b,kk=kk,Acc=Acc)-target,1e-6,1.0)
cases=[dict(name='T5',T=5),dict(name='T50',T=50),dict(name='T200',T=200),
       dict(name='T25_k015',T=25,k=kreq(25,0.15)),dict(name='T25_k010',T=25,k=kreq(25,0.10)),
       dict(name='T25_nogutter',T=25,catch=1.0),dict(name='T25_k2',T=25,k=2*K0)]
for c_ in cases:
    kk=c_.get('k',K0); Acc=Ac if c_.get('catch') is None else Ac_nogutter
    c_['pred']=float(peak_depth(ip(c_['T']),Ac,a,b,kk=kk,Acc=Acc)); c_['k_per_h']=kk*3600; c_['Ac']=Acc
    c_['Q_out_at_peak_Ls']=float(kk*V_of(zc[GY,GX]+c_['pred'])*1000)
json.dump(dict(frozen_at=datetime.datetime.now().isoformat(),law=dict(Ac=Ac,a=a,b=b),cases=cases),open(f'{OUT}/canteen_pred.json','w'),indent=1)
print('frozen',[(c_['name'],round(c_['pred'],3),round(c_['k_per_h'],2)) for c_ in cases],flush=True)
T0=time.time()
for c_ in cases:
    g=load_engine(); c,z0,shift=surveyed_campus_k(g); fitted_tide(g)
    g['RUN']['rain']['return_period_yr']=c_['T']; rain_fn,t_end,t_ref=storm(g)
    kw={'canteen_drain_k_per_h':c_['k_per_h']}
    if c_.get('catch') is not None: kw['canteen_catch_mult']=c_['catch']
    P=params(g,**kw); run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
    r=run(gauge=gauge,t_end=t_end,**P)
    c_['ca']=float(r.h_max[GY,GX]); c_['drained']=float(r.volumes['drained']); c_['peak_field_max']=float(np.nanmax(r.h_max))
    print(c_['name'],'pred %.3f CA %.3f'%(c_['pred'],c_['ca']),round(time.time()-T0),flush=True)
json.dump(dict(law=dict(Ac=Ac,a=a,b=b),cases=cases),open(f'{OUT}/canteen_test.json','w'),indent=1)
print('done',flush=True)
