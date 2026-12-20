import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Section 3.14: the beach slope at which each named storm's total water level would just reach the crest, the return period of
# overwash at that slope (maximum-likelihood GEV on the 18 annual maxima, as in twl.py), the Subic residual on the morning of the
# timed readings of G (28 October 2026), and the months of the annual maxima.
# Needs out/risk_design.json (risk_design.py), out/subic_long.pkl (subic_long.py) and hazard/twl_hourly.pkl (twl.py).
import json,numpy as np,pandas as pd
from twl import runup,G0,C0,YRS,gev_fit,rp_of
H=ROOT+'/hazard'; OUT=ROOT+'/out'
D=pd.read_pickle(f'{H}/twl_hourly.pkl')
ok=D.zd.notna()&D.index.year.isin(YRS); Dc=D[ok&((D.Hs>1.0)|(D.zd>0.5))]; yr=Dc.index.year.values; uy=np.array(YRS)
def annual_max(beta):
    R2,_,_=runup(Dc.Hs.values,Dc.Tp.values,Dc.Dir.values,beta); t=Dc.zd.values+R2
    return np.array([t[yr==y].max() for y in uy]),t
res={}
# 1. named storms of Table 32: the slope from risk_design.py (entry of the storm's own year) and the return period of overwash at it
RD=json.load(open(f'{OUT}/risk_design.json'))
for name,year in (('Juan',2010),('Pedring',2011),('Ompong',2018),('Paeng',2022),('Kristine',2024),('Uwan',2025)):
    e=[s for s in RD['storm_beta'] if s['storm'].startswith(name) and s['t'].startswith(str(year))][0]
    am,_=annual_max(e['beta_star']); res[name]=dict(beta=e['beta_star'],rp=float(rp_of(G0+C0,gev_fit(am))))
# 2. Subic residual (observed minus tide) over the readings of 28 October 2026 (07:30-19:30 PHT; the fast-delivery record ends at 08:00 UTC)
S=pd.read_pickle(f'{OUT}/subic_long.pkl').set_index('t')
r=S.loc['2026-10-27 23:00':'2026-10-28 11:30','res']
res['reading_resid']=dict(mean=float(r.mean()),min=float(r.min()),max=float(r.max()))
# 3. month of each annual maximum of the total water level at a beach slope of 0.10
_,t10=annual_max(0.10); mon=Dc.index.month.values
res['amax_months']=[int(mon[yr==y][np.argmax(t10[yr==y])]) for y in uy]
json.dump(res,open(f'{OUT}/twl_extra.json','w')); print(res)
