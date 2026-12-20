import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# total water level at the east fence: storm tide (Subic) + wave run-up on the beach (Stockdon et al., 2006),
# storm-impact regimes of Sallenger (2000) with the fence foot G and crest G + c, annual maxima and GEV return periods
import json,numpy as np,pandas as pd
from scipy import stats
H=ROOT+'/hazard'; OUT=ROOT+'/out'
G0,C0=0.76,2.08; THN=273.0; BETAS=(0.05,0.075,0.10,0.125,0.15); B0=0.10
D=pd.read_pickle(f'{H}/joint_hourly.pkl')
def runup(Hs,Tp,Dir,beta,thn=THN,bias=1.0):
    H0=bias*Hs*np.sqrt(np.clip(np.cos(np.radians(Dir-thn)),0,None)); L0=9.81*Tp**2/(2*np.pi); S=np.sqrt(H0*L0)
    setup=0.35*beta*S; swash=np.sqrt(H0*L0*(0.563*beta**2+0.004)); return 1.1*(setup+swash/2), 1.1*setup, H0
def regimes(twl,rlow,G=G0,c=C0):
    r=np.full(len(twl),0); r[twl>=G]=1; r[twl>=G+c]=2; r[rlow>=G+c]=3; return r
def year_cov(D):
    cov=D.zd.notna().groupby(D.index.year).mean(); return cov[cov>=0.8].index.values
YRS=year_cov(D)
def gev_fit(x):
    c,loc,sc=stats.genextreme.fit(x); return c,loc,sc
def rp_of(level,par):
    c,loc,sc=par; p=stats.genextreme.sf(level,c,loc,sc); return np.inf if p<=0 else 1/p
def rl_of(T,par):
    c,loc,sc=par; return float(stats.genextreme.isf(1/T,c,loc,sc))
if __name__=='__main__':
    res={'beta':{},'meta':dict(G=G0,c=C0,crest=G0+C0,theta_n=THN,years=[int(y) for y in YRS])}
    rng=np.random.default_rng(7)
    for b in BETAS:
        R2,set_,H0=runup(D.Hs.values,D.Tp.values,D.Dir.values,b)
        twl=D.zd.values+R2; rlow=D.zd.values+set_
        ok=np.isfinite(twl); reg=regimes(np.where(ok,twl,-9),np.where(ok,rlow,-9))
        T=pd.Series(twl,index=D.index)
        am=T.groupby(T.index.year).max().loc[YRS]
        par=gev_fit(am.values)
        # parametric bootstrap of the return period of the crest and of the 10/100-yr levels
        bt=[]
        for _ in range(300):
            xs=stats.genextreme.rvs(*par,size=len(am),random_state=rng)
            try: pp=gev_fit(xs); bt.append((rp_of(G0+C0,pp),rl_of(10,pp),rl_of(100,pp)))
            except Exception: pass
        bt=np.array(bt)
        hrs=pd.Series(reg,index=D.index)[ok]
        per_year={k:float(((hrs==i).groupby(hrs.index.year).sum().loc[YRS]).mean()) for i,k in enumerate(('swash','collision','overwash','inundation'))}
        yrs_over=int(((hrs>=2).groupby(hrs.index.year).sum().loc[YRS]>0).sum())
        yrs_coll=int(((hrs>=1).groupby(hrs.index.year).sum().loc[YRS]>0).sum())
        res['beta'][str(b)]=dict(amax=dict(zip(map(int,am.index),map(float,am.values))),gev=list(map(float,par)),
            rl={str(t):rl_of(t,par) for t in (2,5,10,25,50,100)},rp_crest=rp_of(G0+C0,par),
            rp_crest_ci=[float(np.nanpercentile(bt[:,0],5)),float(np.nanpercentile(bt[:,0],95))],
            rl100_ci=[float(np.percentile(bt[:,2],5)),float(np.percentile(bt[:,2],95))],
            hours_per_year=per_year,years_with_overwash=yrs_over,years_with_collision=yrs_coll,n_years=len(YRS),
            record=dict(t=str(T.idxmax()),twl=float(T.max()),zd=float(D.zd[T.idxmax()]),Hs=float(D.Hs[T.idxmax()]),Tp=float(D.Tp[T.idxmax()]),tc=str(D.tc_name[T.idxmax()])))
        print(b, 'rp_crest',round(res['beta'][str(b)]['rp_crest'],1),'rl100',round(rl_of(100,par),2),'yrs over',yrs_over,'/',len(YRS),per_year)
    # event catalogue at the central slope: the highest TWL of each named storm within 500 km, plus the annual maxima
    R2,set_,H0=runup(D.Hs.values,D.Tp.values,D.Dir.values,B0)
    D['H0']=H0; D['R2']=R2; D['TWL']=D.zd+R2; D['Rlow']=D.zd+set_
    ev=[]
    for sid,gg in D[(D.tc_km<500)&D.TWL.notna()].groupby('tc_sid'):
        i=gg.TWL.idxmax(); ev.append(dict(sid=sid,name=gg.tc_name.iloc[0],t=str(i),twl=float(gg.TWL.max()),zd=float(D.zd[i]),R2=float(D.R2[i]),Hs=float(D.Hs[i]),H0=float(D.H0[i]),Tp=float(D.Tp[i]),Dir=float(D.Dir[i]),km=float(gg.tc_km.min()),zd_max=float(gg.zd.max()),Hs_max=float(gg.Hs.max())))
    ev=sorted(ev,key=lambda e:-e['twl']); res['tc_events']=ev[:40]
    for e in ev[:20]: print(e['t'][:13],e['name'][:10].ljust(10),'TWL %.2f zd %.2f R2 %.2f Hs %.2f H0 %.2f Tp %.1f Dir %.0f km %.0f'%(e['twl'],e['zd'],e['R2'],e['Hs'],e['H0'],e['Tp'],e['Dir'],e['km']))
    # share of the annual maximum TWL caused by a tropical cyclone within 500 km
    am_t=D.TWL.groupby(D.index.year).idxmax().loc[YRS]
    res['amax_tc_share']=float(np.mean([D.tc_km[t]<500 for t in am_t]))
    res['amax_events']=[dict(year=int(y),t=str(t),twl=float(D.TWL[t]),zd=float(D.zd[t]),Hs=float(D.Hs[t]),tc=str(D.tc_name[t]) if D.tc_km[t]<500 else '') for y,t in am_t.items()]
    D[['rain','zd','tide','res','Hs','Tp','Dir','H0','R2','TWL','Rlow','tc_km','tc_name','tc_sid']].to_pickle(f'{H}/twl_hourly.pkl')
    json.dump(res,open(f'{OUT}/twl.json','w'),indent=1)
    print('amax TC share',res['amax_tc_share'])
