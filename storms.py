import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# named storms: PAGASA warning band for Santa Cruz, measured Subic storm tide, ERA5 offshore waves, total water level at the
# fence for three beach slopes, and the slope at which the storm would just reach the crest
import json,numpy as np,pandas as pd
from scipy.optimize import brentq
from twl import runup,G0,C0
H=ROOT+'/hazard'; OUT=ROOT+'/out'
D=pd.read_pickle(f'{H}/twl_hourly.pkl')
PG=json.load(open(f'{OUT}/pagasa_stacruz.json'))
band={}
rank={'1.0 - 2.0 meters':1,'1':1,'1.0 – 2 .0 meters':1,'2.1 - 3.0 meters':2,'More than 3.0 meters':3}
lab={1:'1.0–2.0',2:'2.1–3.0',3:'>3.0'}
for r in PG:
    s=r['storm'].upper(); s='PAENG' if 'PAENG' in s else s; band[s]=max(band.get(s,0),rank.get(r['band'],0))
storms=[('Juan','MEGI',2010),('Pedring','NESAT',2011),('Ompong','MANGKHUT',2018),('Rosita','YUTU',2018),('Ulysses','VAMCO',2020),
        ('Paeng','NALGAE',2022),('Kristine','TRAMI',2024),('Nika','TORAJI',2024),('Pepito','MAN-YI',2024),('Emong','CO-MAY',2025),
        ('Opong','BUALOI',2025),('Paolo','MATMO',2025),('Ramil','FENGSHEN',2025),('Uwan','FUNG-WONG',2025)]
rows=[]
for loc,intl,yr in storms:
    g=D[(D.tc_name==intl)&(D.index.year==yr)&(D.tc_km<800)]
    if len(g)==0: print('missing',loc); continue
    w=D.loc[g.index[0]-pd.Timedelta('12h'):g.index[-1]+pd.Timedelta('24h')]
    out=dict(local=loc,intl=intl,year=yr,closest_km=float(g.tc_km.min()),pagasa=lab.get(band.get(loc.upper(),0),'—'),
             zd_max=float(w.zd.max()) if w.zd.notna().any() else None,Hs_max=float(w.Hs.max()),rain_max_day=float(w.rain.resample('D').sum().max()))
    for b in (0.05,0.075,0.10):
        R2,_,_=runup(w.Hs.values,w.Tp.values,w.Dir.values,b); out[f'twl_{b}']=float(np.nanmax(w.zd.values+R2)) if w.zd.notna().any() else None
    f=lambda b: np.nanmax(w.zd.values+runup(w.Hs.values,w.Tp.values,w.Dir.values,b)[0])-(G0+C0)
    out['beta_star']=float(brentq(f,0.003,0.6)) if w.zd.notna().any() and f(0.003)<0<f(0.6) else None
    rows.append(out)
json.dump(rows,open(f'{OUT}/storms.json','w'),indent=1)
for r in rows: print(r['local'].ljust(9),r['year'],r['pagasa'].ljust(8),'zd %.2f Hs %.2f rain %.0f TWL %.2f/%.2f/%.2f b* %s km %.0f'%(r['zd_max'] or -1,r['Hs_max'],r['rain_max_day'],r['twl_0.05'] or -1,r['twl_0.075'] or -1,r['twl_0.1'] or -1,r['beta_star'] and round(r['beta_star'],3),r['closest_km']))
