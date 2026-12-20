import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# fence design for wave run-up, critical beach slopes, the beach slope implied by school observations of named storms,
# and Sobol indices of the overwash return period (Saltelli sampling; L-moment GEV on the 18 annual maxima)
import json,numpy as np,pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import gamma as Gf
from SALib.sample import sobol as ssob
from SALib.analyze import sobol as asob
from twl import runup,G0,C0,YRS
H=ROOT+'/hazard'; OUT=ROOT+'/out'
D=pd.read_pickle(f'{H}/twl_hourly.pkl')
TW=json.load(open(f'{OUT}/twl.json'))
res={}
# 1. crest needed so that the 2% run-up of the T-year storm stays below it, for each slope and sea-level rise
rows=[]
for b,v in TW['beta'].items():
    for T in ('10','50','100'):
        for slr in (0.0,0.2,0.5):
            rows.append(dict(beta=float(b),T=int(T),slr=slr,twl=v['rl'][T]+slr,raise_m=max(0.0,v['rl'][T]+slr-(G0+C0))))
res['crest']=rows
# 2. lmom GEV (vectorized) and the closed-form slope dependence
def lmom_gev(x):            # x: (..., n) annual maxima -> xi, alpha, k (Hosking 1990)
    x=np.sort(x,axis=-1); n=x.shape[-1]; j=np.arange(1,n+1)
    b0=x.mean(-1); b1=(x*(j-1)/(n-1)).mean(-1); b2=(x*(j-1)*(j-2)/((n-1)*(n-2))).mean(-1)
    l1=b0; l2=2*b1-b0; l3=6*b2-6*b1+b0; t3=l3/l2
    c=2/(3+t3)-np.log(2)/np.log(3); k=7.8590*c+2.9554*c**2
    al=l2*k/((1-2**(-k))*Gf(1+k)); xi=l1-al*(1-Gf(1+k))/k; return xi,al,k
def gev_rl(T,xi,al,k): return xi+al/k*(1-(-np.log(1-1/T))**k)
def gev_rp(x,xi,al,k):
    y=1-k*(x-xi)/al; F=np.where(y>0,np.exp(-np.clip(y,1e-300,None)**(1/k)),np.where(k>0,1.0,0.0)); return 1/np.clip(1-F,1e-12,None)
# candidate hours: every hour that could hold an annual maximum
ok=D.zd.notna()&D.index.year.isin(YRS)
Dc=D[ok&((D.Hs>1.0)|(D.zd>0.5))]
yr=Dc.index.year.values; uy=np.array(YRS)
def annual_max(beta,G,bias,thn,ratio,slr=0.0):
    R2,_,_=runup(Dc.Hs.values,Dc.Tp.values,Dc.Dir.values,beta,thn=thn,bias=bias)
    t=ratio*Dc.zd.values+R2+slr
    return np.array([t[yr==y].max() for y in uy])
am0=annual_max(0.10,G0,1.0,273.0,1.0); xi,al,k=lmom_gev(am0)
res['lmom_check']=dict(rl100=float(gev_rl(100,xi,al,k)),rp_crest=float(gev_rp(G0+C0,xi,al,k)),mle_rl100=TW['beta']['0.1']['rl']['100'],mle_rp=TW['beta']['0.1']['rp_crest'])
# critical slope: the 10- and 100-year TWL equal the crest
def rl_beta(beta,T): a=annual_max(beta,G0,1.0,273.0,1.0); return float(gev_rl(T,*lmom_gev(a)))
res['beta_crit']={str(T):brentq(lambda b: rl_beta(b,T)-(G0+C0),0.02,0.2) for T in (2,10,100)}
# 3. the slope at which each named storm's TWL would just reach the crest (a school report of no overtopping bounds the slope)
named={'FUNG-WONG':'Uwan (Nov 2025)','TRAMI':'Kristine (Oct 2024)','NALGAE':'Paeng (Oct 2022)','MAN-YI':'Pepito (Nov 2024)','TORAJI':'Nika (Nov 2024)','CO-MAY':'Emong (Jul 2025)','MEGI':'Juan (Oct 2010)','NESAT':'Pedring (Sep 2011)','MANGKHUT':'Ompong (Sep 2018)','YUTU':'Rosita (Oct 2018)'}
res['storm_beta']=[]
for sid,gg in D[(D.tc_km<600)].groupby('tc_sid'):
    nm=gg.tc_name.iloc[0]
    if nm not in named or gg.index[0].year<2007: continue
    w=D.loc[gg.index[0]-pd.Timedelta('1D'):gg.index[-1]+pd.Timedelta('1D')]
    if w.zd.notna().sum()<24: continue
    def f(b):
        R2,_,_=runup(w.Hs.values,w.Tp.values,w.Dir.values,b); return np.nanmax(w.zd.values+R2)-(G0+C0)
    bstar=brentq(f,0.005,0.5) if f(0.005)<0<f(0.5) else None
    R2,_,_=runup(w.Hs.values,w.Tp.values,w.Dir.values,0.10); tw=w.zd.values+R2; i=int(np.nanargmax(tw))
    res['storm_beta'].append(dict(storm=named[nm],intl=nm,t=str(w.index[i]),twl_010=float(tw[i]),zd=float(w.zd.values[i]),zd_max=float(np.nanmax(w.zd.values)),Hs_max=float(w.Hs.max()),beta_star=bstar))
res['storm_beta']=sorted(res['storm_beta'],key=lambda r:r['t'])
# 4. Sobol indices (Saltelli) of log10 return period of overwash and of the 100-yr TWL minus the crest
prob={'num_vars':5,'names':['Beach slope','Ground height G','ERA5 wave bias','Shore-normal angle','Storm-tide ratio'],
      'bounds':[[0.05,0.15],[0.63,0.89],[0.9,1.3],[263.0,283.0],[0.6,1.2]]}
X=ssob.sample(prob,512,calc_second_order=False,seed=11)
Y1=np.empty(len(X)); Y2=np.empty(len(X))
for i,(b,G,bias,thn,ra) in enumerate(X):
    a=annual_max(b,G,bias,thn,ra); p=lmom_gev(a); Y1[i]=np.log10(min(gev_rp(G+C0,*p),1e4)); Y2[i]=gev_rl(100,*p)-(G+C0)
S1=asob.analyze(prob,Y1,calc_second_order=False,seed=12); S2=asob.analyze(prob,Y2,calc_second_order=False,seed=12)
res['sobol']=dict(names=prob['names'],bounds=prob['bounds'],n=len(X),
    log10_rp=dict(S1=S1['S1'].tolist(),ST=S1['ST'].tolist(),S1_conf=S1['S1_conf'].tolist(),ST_conf=S1['ST_conf'].tolist(),median=float(np.median(Y1)),p5=float(np.percentile(Y1,5)),p95=float(np.percentile(Y1,95))),
    margin100=dict(S1=S2['S1'].tolist(),ST=S2['ST'].tolist(),S1_conf=S2['S1_conf'].tolist(),ST_conf=S2['ST_conf'].tolist(),median=float(np.median(Y2)),p5=float(np.percentile(Y2,5)),p95=float(np.percentile(Y2,95)),
                   frac_over=float(np.mean(Y2>0))))
json.dump(res,open(f'{OUT}/risk_design.json','w'),indent=1)
print(json.dumps({k:res[k] for k in ('lmom_check','beta_crit','storm_beta')},indent=1))
for n,a,b_,c,d in zip(prob['names'],res['sobol']['log10_rp']['S1'],res['sobol']['log10_rp']['ST'],res['sobol']['margin100']['S1'],res['sobol']['margin100']['ST']): print(n.ljust(20),'logRP S1 %.2f ST %.2f | margin S1 %.2f ST %.2f'%(a,b_,c,d))
print('logRP median/5/95',res['sobol']['log10_rp']['median'],res['sobol']['log10_rp']['p5'],res['sobol']['log10_rp']['p95'],'margin',res['sobol']['margin100'])
