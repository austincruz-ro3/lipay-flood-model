import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# The full Subic Bay record (UHSLC station 382, hourly, 2007-2026): sea-level trend, multi-year tide fit,
# annual maxima of the storm tide with a GEV fit, the storms of 2024-2025, and a check of COAST-RP at the gauge
import json,numpy as np,pandas as pd,utide,warnings
from scipy.stats import genextreme
warnings.filterwarnings('ignore')
OUT=ROOT+'/out'
d=pd.read_csv(ROOT+'/h382_fast.csv',header=None,names=['y','m','d','h','v'])
d['t']=pd.to_datetime(dict(year=d.y,month=d.m,day=d.d,hour=d.h),utc=True)
d=d[d.v>-30000].copy(); d['z']=d.v/1000.0
# 1. annual means and the linear trend (years at least 80% complete)
ann=d.groupby('y').agg(n=('z','size'),z=('z','mean')); ann=ann[ann.n>=0.8*8760]
A=np.vstack([ann.index.values-2015.0,np.ones(len(ann))]).T; coef,res,_,_=np.linalg.lstsq(A,ann.z.values,rcond=None)
resid=ann.z.values-A@coef; se=np.sqrt(resid@resid/(len(ann)-2)/np.sum((ann.index.values-ann.index.values.mean())**2))
trend=dict(mm_per_yr=1000*coef[0],se_mm=1000*se,years=[int(ann.index.min()),int(ann.index.max())],n_years=len(ann))
# 2. multi-year tide fit on the detrended record; levels are expressed relative to the mean sea level of 2026
tt=(d.t-pd.Timestamp('2015-01-01',tz='UTC')).dt.total_seconds().values/86400/365.25
d['zd']=d.z-coef[0]*(tt-(2026.5-2015.0))-coef[1]          # detrended, zero = mean sea level in mid-2026
time=d.t.dt.tz_localize(None).values
co=utide.solve(time,d.zd.values,lat=14.77,method='ols',conf_int='none',trend=False,nodal=True,verbose=False)
tide=utide.reconstruct(time,co,verbose=False).h; d['tide']=tide; d['res']=d.zd-d.tide
ss=1-np.var(d.res)/np.var(d.zd)
# 3. annual maxima (years at least 80% complete) of the storm tide (detrended total) and of the residual
g=d.groupby('y'); full=g.size()>=0.8*8760
amax=g.zd.max()[full]; rmax=g.res.max()[full]
c,loc,sc=genextreme.fit(amax.values)
T=np.array([2,5,10,25,50,100,250,500,1000]); rl=genextreme.isf(1/T,c,loc,sc)
rng=np.random.default_rng(1); boot=[]
for _ in range(1000):
    s=rng.choice(amax.values,len(amax),replace=True)
    try: cb,lb,sb=genextreme.fit(s); boot.append(genextreme.isf(1/T,cb,lb,sb))
    except Exception: pass
boot=np.array(boot); lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
top=d.nlargest(400,'zd'); ev=[]
for _,r in top.iterrows():
    if all(abs((r.t-e['t']).total_seconds())>3*86400 for e in ev): ev.append(dict(t=r.t,z=r.zd,tide=r.tide,res=r.res))
    if len(ev)==8: break
# 4. the storms named in the PAGASA warnings for Santa Cruz (UTC windows around the warnings)
storms={'Kristine 2024':('2024-10-22','2024-10-26'),'Nika 2024':('2024-11-10','2024-11-13'),'Pepito 2024':('2024-11-16','2024-11-19'),
        'Emong 2025':('2025-07-23','2025-07-26'),'Opong 2025':('2025-09-25','2025-09-28'),'Paolo 2025':('2025-10-02','2025-10-05'),
        'Ramil 2025':('2025-10-18','2025-10-22'),'Uwan 2025':('2025-11-08','2025-11-12')}
storms['Paeng 2022']=('2022-10-28','2022-11-01')     # Severe Tropical Storm Paeng (Nalgae): PAGASA surge warnings 1.0-2.0 m for the coast (Table 29)
st={}
for k,(a,b) in storms.items():
    w=d[(d.t>=pd.Timestamp(a,tz='UTC'))&(d.t<pd.Timestamp(b,tz='UTC'))]
    st[k]=None if len(w)<24 else dict(hours=int(len(w)),max_total=float(w.zd.max()),max_res=float(w.res.max()),t_max=str(w.loc[w.zd.idxmax(),'t']))
out=dict(trend=trend,tide=dict(n_const=int(len(co['name'])),var_explained=float(ss),M2=float(co['A'][list(co['name']).index('M2')]),K1=float(co['A'][list(co['name']).index('K1')]),
                              mhhw=float(d.groupby(d.t.dt.date).tide.max().mean()),hat=float(d.tide.max())),
         amax=dict(years=[int(y) for y in amax.index],values=[float(v) for v in amax.values],res_values=[float(v) for v in rmax.values],
                   record=float(amax.max()),record_year=int(amax.idxmax())),
         gev=dict(shape=float(c),loc=float(loc),scale=float(sc),T=T.tolist(),rl=rl.tolist(),lo=lo.tolist(),hi=hi.tolist()),
         top_events=[dict(t=str(e['t']),z=float(e['z']),tide=float(e['tide']),res=float(e['res'])) for e in ev],storms=st,
         coverage=dict(first=str(d.t.min()),last=str(d.t.max()),hours=int(len(d))))
json.dump(out,open(f'{OUT}/subic_long.json','w'),indent=1)
d[['t','zd','tide','res']].to_pickle(f'{OUT}/subic_long.pkl')
print(json.dumps({k:v for k,v in out.items() if k not in ('amax',)},indent=1,default=str)[:3500]); print('amax',[round(v,2) for v in out['amax']['values']])
