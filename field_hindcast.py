import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# field check, Thursday 6 November 2025 (photos at about 14:50-15:00 PHT): cellular-automaton runs with the hourly rain of
# ERA5 and ECMWF IFS (9 km) at Sta. Cruz, and with a 30-min local downpour added at 14:00, to find the intensity that brings
# the canteen to the reported depth of about 0.20 m (8 in)
import sys,json,pickle,numpy as np,pandas as pd,time
sys.path.insert(0,ROOT); from lib2 import *
OUT=ROOT+'/out'
R=pd.read_pickle(ROOT+'/field/rain_models_nov2025.pkl')
T0=pd.Timestamp('2025-11-06 11:00')          # model time 0 (PHT); hourly values are totals for the hour ending at the stamp
def series_fn(s,burst=None):
    s=s.loc['2025-11-06 12:00':'2025-11-06 19:00'].fillna(0.0)
    edges=np.array([((t-T0)/pd.Timedelta('1s'))-3600 for t in s.index]+[((s.index[-1]-T0)/pd.Timedelta('1s'))])
    vals=s.values/3.6e6                       # mm per hour -> m/s
    def f(t):
        k=int(np.searchsorted(edges,t,side='right'))-1; r=float(vals[k]) if 0<=k<len(vals) else 0.0
        if burst and burst[0]<=t<burst[1]: r=max(r,burst[2]/3.6e6)
        return r
    return f,float(edges[-1])+3*3600
g0=load_engine(); ridf=g0['ridf_depth_mm']
res=dict(ridf_30min_mm={str(T):float(ridf(T,30.0)) for T in (2,5,10)},ridf_60min_mm={str(T):float(ridf(T,60.0)) for T in (2,5)},runs=[])
B0=(14-11)*3600-3600     # 13:00-14:00 hour block starts at model 7200 s; burst 13:30-14:00 PHT
cases=[('ERA5 hourly',R['era5'],None),('ECMWF IFS 9 km hourly',R['ecmwf_ifs'],None)]
for X in (20,30,40,60):
    cases.append((f'ERA5 + 30-min downpour {X} mm/h',R['era5'],(B0+1800,B0+3600,X)))
for X in (30,40):
    cases.append((f'ERA5 + 60-min downpour {X} mm/h',R['era5'],(B0,B0+3600,X)))
t0=time.time()
for name,s,burst in cases:
    g=load_engine(); c,z0,shift=surveyed_campus_k(g,canteen='two_step'); fitted_tide(g)
    rain_fn,t_end=series_fn(s,burst)
    run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); P=params(g)
    r=run(gauge=gauge,t_end=t_end,**P)
    hm=np.array(r.h_max)
    out=dict(name=name,burst=burst,canteen_peak=float(hm[9,35]),field_max=float(np.nanmax(hm)),wet_area_5cm=float((hm>0.05).sum()*1.0859**2),
             rain_total_mm=float(sum(rain_fn(t)*60 for t in np.arange(0,t_end,60))*1000))
    res['runs'].append(out); pickle.dump(hm,open(f'{OUT}/field_hmax_{len(res["runs"])}.pkl','wb'))
    print(name,'canteen %.3f  max %.3f  wet>5cm %.0f m2  rain %.1f mm'%(out['canteen_peak'],out['field_max'],out['wet_area_5cm'],out['rain_total_mm']),round(time.time()-t0),flush=True)
json.dump(res,open(f'{OUT}/field_hindcast.json','w'),indent=1); print(res['ridf_30min_mm'],res['ridf_60min_mm'])
