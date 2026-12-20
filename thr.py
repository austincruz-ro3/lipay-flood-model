import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np,pandas as pd
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); T,t,eta=fitted_tide(g)
ts=g['tide_series_m']
tt=pd.date_range('2026-10-27 23:30','2026-10-28 11:30',periods=9)   # 07:30-19:30 PHT in UTC
e=np.array([float(ts(T,[0.0],start=x)[0]) for x in tt])
print('fitted tide at readings',e.round(3),'rise',round(e.max()-e.min(),3),'net change',round(e[-1]-e[0],3),'mean',round(e.mean(),3))
# spring high and neap high from a month
hh=np.arange(0,30*24,0.25)*3600
eta_m=ts(T,hh,start='2026-08-16 00:00')
days=eta_m.reshape(30,-1).max(1); print('daily high: max',days.max().round(3),'min',days.min().round(3),'median',np.median(days).round(3))
rng=np.random.default_rng(20261219); N=200000
G0,c0,T0=0.76,2.08,0.81
res={}
def summar(x): return dict(mean=float(x.mean()),p2_5=float(np.percentile(x,2.5)),p97_5=float(np.percentile(x,97.5)),sd=float(x.std()))
for name,cx in (('fence',2.08),('seawall',2.48)):
    eG_read=rng.normal(0,0.03,N); eG_tide=rng.normal(0,0.055,N); eT=rng.normal(0,0.055,N)
    ec=rng.normal(0,0.015,N)
    S_ind=(G0+eG_read+eG_tide)+(cx+ec)-(T0+eT)
    S_cor=(G0+eG_read+eG_tide)+(cx+ec)-(T0+eG_tide)
    res[name]={'independent':summar(S_ind),'correlated_tide_error':summar(S_cor)}
# one-at-a-time contributions (fence)
oat={'G (reading scatter, SE 0.03)':0.03,'G (tide-fit error 0.055)':0.055,'fence height (0.015)':0.015,'tide at peak (0.055)':0.055}
res['oat_sd']=oat
# tide amplitude factor scenario a: true tide = a * fitted tide
A=np.array([0.43,0.6,0.8,1.0]); res['amp']=[]
for a in A:
    G=G0+(a-1)*e.mean(); Tp=a*T0
    res['amp'].append(dict(a=float(a),G=float(G),T=float(Tp),S_fence=float(G+2.08-Tp),S_wall=float(G+2.48-Tp)))
res['tide_phase']=dict(spring_high=float(days.max()),median_high=float(np.median(days)),neap_high=float(days.min()))
res['readings_tide']=dict(mean=float(e.mean()),rise=float(e.max()-e.min()))
json.dump(res,open('out/threshold.json','w'),indent=1); print(json.dumps(res,indent=1))
