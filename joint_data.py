import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# builds one hourly table (UTC) of the three drivers at the campus, 2007-2025:
#   rain  : NASA POWER hourly PRECTOTCORR (MERRA-2, bias-corrected), mm/h, at 15.77 N 119.91 E
#   zd    : Subic Bay storm tide (tide + surge) about mean sea level of 2026, m (UHSLC station 382, detrended)
#   Hs,Tp,Dir : ERA5 waves offshore (mean of the 0.5-degree points 16.0 N and 15.5 N at 119.5 E)
#   tc_km, tc_name : distance to the nearest tropical-cyclone centre (IBTrACS v04r01, interpolated to hourly)
import json,glob,numpy as np,pandas as pd,os
W=ROOT; H=f'{W}/hazard'
CAMPUS=(15.77,119.91)
idx=pd.date_range('2007-01-01 00:00','2025-12-31 23:00',freq='h',tz='UTC')
D=pd.DataFrame(index=idx)
# rain
r={}
for f in sorted(glob.glob(f'{H}/power_*.json')):
    p=json.load(open(f))['properties']['parameter']['PRECTOTCORR']
    for k,v in p.items(): r[pd.Timestamp(f'{k[:4]}-{k[4:6]}-{k[6:8]} {k[8:10]}:00',tz='UTC')]=np.nan if v<=-998 else v
D['rain']=pd.Series(r).reindex(idx)
# storm tide
s=pd.read_pickle(f'{W}/out/subic_long.pkl').set_index('t')
s=s[~s.index.duplicated()]
for k in ('zd','tide','res'): D[k]=s[k].reindex(idx)
# waves
def wv(f):
    h=json.load(open(f))['hourly']; t=pd.to_datetime(h['time']).tz_localize('UTC')
    return pd.DataFrame({k:np.array([np.nan if x is None else x for x in h[k]],float) for k in ('wave_height','wave_period','wave_peak_period','wave_direction')},index=t)
a=wv(f'{H}/era5w_16.0_119.5.json'); b=wv(f'{H}/era5w_15.5_119.5.json')
D['Hs']=((a.wave_height+b.wave_height)/2).reindex(idx)
Tm=((a.wave_period+b.wave_period)/2).reindex(idx); Tp=((a.wave_peak_period+b.wave_peak_period)/2).reindex(idx)
ok=Tp.notna()&Tm.notna(); ratio=float(np.median(Tp[ok]/Tm[ok]))
D['Tp']=Tp.fillna(ratio*Tm); D['Tm']=Tm
ux=a.wave_height*np.sin(np.radians(a.wave_direction))+b.wave_height*np.sin(np.radians(b.wave_direction))
uy=a.wave_height*np.cos(np.radians(a.wave_direction))+b.wave_height*np.cos(np.radians(b.wave_direction))
D['Dir']=(np.degrees(np.arctan2(ux,uy))%360).reindex(idx)
# tropical cyclones
ib=pd.read_csv(f'{H}/ibtracs/wp.csv',skiprows=[1],usecols=['SID','SEASON','NAME','ISO_TIME','LAT','LON','WMO_WIND','USA_WIND','TOKYO_WIND','NATURE'],low_memory=False)
ib=ib[(ib.SEASON>=2006)&(ib.SEASON<=2026)].copy()
ib['t']=pd.to_datetime(ib.ISO_TIME).dt.tz_localize('UTC')
for k in ('LAT','LON','WMO_WIND','USA_WIND','TOKYO_WIND'): ib[k]=pd.to_numeric(ib[k],errors='coerce')
def hav(la1,lo1,la2,lo2):
    la1,lo1,la2,lo2=map(np.radians,(la1,lo1,la2,lo2))
    return 6371*2*np.arcsin(np.sqrt(np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2))
best=pd.Series(np.inf,index=idx); name=pd.Series('',index=idx,dtype=object); sid=pd.Series('',index=idx,dtype=object)
for k,gg in ib.groupby('SID'):
    gg=gg.dropna(subset=['LAT','LON']).sort_values('t').drop_duplicates('t')
    if len(gg)<2: continue
    if hav(gg.LAT,gg.LON,*CAMPUS).min()>1500: continue
    th=pd.date_range(gg.t.iloc[0].ceil('h'),gg.t.iloc[-1].floor('h'),freq='h')
    th=th[(th>=idx[0])&(th<=idx[-1])]
    if len(th)==0: continue
    E0=pd.Timestamp('2000-01-01',tz='UTC'); x=((gg.t-E0)/pd.Timedelta('1h')).values.astype(float); xi=((th-E0)/pd.Timedelta('1h')).values.astype(float)
    la=np.interp(xi,x,gg.LAT.values); lo=np.interp(xi,x,gg.LON.values)
    dd=pd.Series(hav(la,lo,*CAMPUS),index=th)
    m=dd<best.reindex(th)
    best.loc[th[m.values]]=dd[m].values; name.loc[th[m.values]]=gg.NAME.iloc[0]; sid.loc[th[m.values]]=k
D['tc_km']=best; D['tc_name']=name; D['tc_sid']=sid
D.to_pickle(f'{H}/joint_hourly.pkl')
cov={k:float(D[k].notna().mean()) for k in ('rain','zd','Hs','Tp','Dir')}
print(cov, 'Tp/Tm',round(ratio,3)); print(D.describe().T)
print('hours with TC within 500 km:',int((D.tc_km<500).sum()))
