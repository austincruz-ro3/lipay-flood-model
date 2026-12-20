import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# dependence between rain, storm tide, waves and total water level at the campus (daily maxima, Philippine days),
# tail dependence, likelihood multiplication factor, the role of tropical cyclones, and a copula Monte Carlo of the
# annual probability that heavy rain and wave overwash of the fence happen in the same storm
import json,numpy as np,pandas as pd,pyvinecopulib as pv
from scipy import stats
H=ROOT+'/hazard'; OUT=ROOT+'/out'
rng=np.random.default_rng(2026)
D=pd.read_pickle(f'{H}/twl_hourly.pkl')
D.index=D.index.tz_convert('Asia/Manila')
d=pd.DataFrame({'rain':D.rain.resample('D').sum(min_count=20),'zd':D.zd.resample('D').max(),'H0':D.H0.resample('D').max(),
                'TWL':D.TWL.resample('D').max(),'tc_km':D.tc_km.resample('D').min()})
d['tc_name']=D.tc_name.resample('D').agg(lambda s: s[D.tc_km.loc[s.index]==D.tc_km.loc[s.index].min()].iloc[0] if len(s) else '')
d=d.loc['2007-03-01':'2025-12-31']
both=d.dropna(subset=['rain','zd','H0','TWL'])
YRS=sorted(set(both.index.year)); NY=len(YRS)
pairs=[('rain','zd'),('rain','H0'),('zd','H0'),('rain','TWL')]
res=dict(n_days=len(both),years=NY)
# 1. Kendall tau on all days and in the typhoon season (Jun-Nov)
res['tau']={}
for a,b in pairs:
    t1,p1=stats.kendalltau(both[a],both[b]); s=both[both.index.month.isin([6,7,8,9,10,11])]; t2,p2=stats.kendalltau(s[a],s[b])
    res['tau'][f'{a}-{b}']=dict(all=float(t1),p_all=float(p1),season=float(t2),p_season=float(p2))
# 2. tail dependence chi(u) and likelihood multiplication factor, with a block bootstrap over years
def chi(x,y,u):
    qx,qy=np.quantile(x,u),np.quantile(y,u); jx=x>qx; return np.mean(y[jx]>qy), np.mean(jx&(y>qy))/((1-u)**2)
res['chi']={}
yr=both.index.year.values
for a,b in pairs:
    out={}
    for u in (0.95,0.98,0.99):
        c0,l0=chi(both[a].values,both[b].values,u); bs=[]
        for _ in range(300):
            ys=rng.choice(YRS,NY,replace=True); idx=np.concatenate([np.where(yr==y)[0] for y in ys])
            bs.append(chi(both[a].values[idx],both[b].values[idx],u))
        bs=np.array(bs)
        out[str(u)]=dict(chi=float(c0),chi_ci=[float(np.percentile(bs[:,0],5)),float(np.percentile(bs[:,0],95))],
                         lmf=float(l0),lmf_ci=[float(np.percentile(bs[:,1],5)),float(np.percentile(bs[:,1],95))],chi_indep=1-u)
    res['chi'][f'{a}-{b}']=out
# 3. tropical cyclones as the common driver: share of the top-1% days of each driver with a cyclone within 500 km
base=float((both.tc_km<500).mean()); res['tc']=dict(base_share=base)
for v in ('rain','zd','H0','TWL'):
    top=both[v]>both[v].quantile(0.99); res['tc'][v]=float((both.tc_km[top]<500).mean())
jt=(both.rain>both.rain.quantile(0.95))&(both.TWL>both.TWL.quantile(0.95))
res['tc']['joint95']=float((both.tc_km[jt]<500).mean()); res['tc']['n_joint95']=int(jt.sum())
# 4. two-sided conditional sampling (Bender et al., 2016; Jane et al., 2020): declustered peaks of one driver (3 days apart),
#    paired with the largest value of the other within +-1 day
def decluster(s,thr,gap=3):
    pk=[];
    for t,v in s[s>thr].sort_values(ascending=False).items():
        if all(abs((t-p).days)>=gap for p in pk): pk.append(t)
    return sorted(pk)
def cond_sample(cv,ov,rate=3.0):
    s=both[cv]; thr=s.sort_values(ascending=False).iloc[int(rate*NY*3)]   # start low, then keep the top rate*NY peaks
    pk=decluster(s,thr)
    pk=sorted(pk,key=lambda t:-s[t])[:int(rate*NY)]
    other=[both[ov].loc[t-pd.Timedelta('1D'):t+pd.Timedelta('1D')].max() for t in pk]
    return pd.DataFrame({cv:[s[t] for t in pk],ov:other},index=pk).sort_index()
def fit_margin(x):
    best=None
    for name in ('genextreme','lognorm','gamma','weibull_min','genpareto'):
        dist=getattr(stats,name)
        try:
            par=dist.fit(x); ll=np.sum(dist.logpdf(x,*par)); aic=2*len(par)-2*ll
            if np.isfinite(aic) and (best is None or aic<best[2]): best=(name,par,aic)
        except Exception: pass
    return best
def fit_copula(u,v):
    data=np.column_stack([u,v])
    ctrl=pv.FitControlsBicop(family_set=[pv.BicopFamily.gaussian,pv.BicopFamily.gumbel,pv.BicopFamily.frank,pv.BicopFamily.clayton,pv.BicopFamily.joe,pv.BicopFamily.indep],selection_criterion='aic')
    cop=pv.Bicop.from_data(data,controls=ctrl); return cop
res['cond']={}
SAMPLES={}
for cv,ov in (('rain','TWL'),('TWL','rain')):
    S=cond_sample(cv,ov); SAMPLES[cv]=S
    u=stats.rankdata(S[cv])/(len(S)+1); v=stats.rankdata(S[ov])/(len(S)+1)
    cop=fit_copula(u,v); tau=stats.kendalltau(S[cv],S[ov])
    mc=fit_margin(S[cv].values); mo=fit_margin(S[ov].values)
    res['cond'][cv]=dict(n=len(S),rate=len(S)/NY,threshold=float(S[cv].min()),tau=float(tau[0]),p=float(tau[1]),
        copula=str(cop.family).split('.')[-1],rotation=int(cop.rotation),par=[float(x) for x in np.ravel(cop.parameters)],
        margin_cond=mc[0],margin_other=mo[0],tc_share=float(np.mean([both.tc_km[t]<500 for t in S.index])))
    SAMPLES[cv+'_fit']=(cop,mc,mo)
# 5. compound storms for each beach slope: rain >= T-yr daily rain and TWL >= fence crest in the same storm (+-1 day)
from twl import runup,BETAS
am_rain=both.rain.groupby(both.index.year).max(); gr=stats.gumbel_r.fit(am_rain.values)
rain_T={T:float(stats.gumbel_r.isf(1/T,*gr)) for T in (2,5,10,25)}
res['rain_T_mm']=rain_T; res['rain_gumbel']=[float(x) for x in gr]
CREST=2.84; NSIM=100000
Dh=pd.read_pickle(f'{H}/twl_hourly.pkl'); Dh.index=Dh.index.tz_convert('Asia/Manila')
def daily_twl(beta):
    R2,_,_=runup(Dh.Hs.values,Dh.Tp.values,Dh.Dir.values,beta); return pd.Series(Dh.zd.values+R2,index=Dh.index).resample('D').max().reindex(both.index)
def joint_years(rain,twl,T):
    hit=set()
    for t in rain.index[rain>=rain_T[T]]:
        if twl.loc[t-pd.Timedelta('1D'):t+pd.Timedelta('1D')].max()>=CREST: hit.add(t.year)
    return hit
def gpd_tail(x,thr):
    c,loc,sc=stats.genpareto.fit(x-thr,floc=0); return c,sc
def sim_set(S,cv,ov,lam,cop,indep):
    n=rng.poisson(lam,NSIM); N=n.sum(); year=np.repeat(np.arange(NSIM),n)
    uv=rng.random((N,2)) if indep else cop.simulate(N,seeds=[int(rng.integers(1e9))])
    thr=S[cv].min(); c,sc=gpd_tail(S[cv].values,thr)
    xc=thr+stats.genpareto.ppf(uv[:,0],c,0,sc)
    xs=np.sort(S[ov].values); xo=np.quantile(xs,uv[:,1])          # empirical margin of the other driver
    return (xc,xo,year) if cv=='rain' else (xo,xc,year)
res['beta_compound']={}
for beta in BETAS:
    tw=daily_twl(beta); B=both.assign(TWL=tw)
    out=dict(empirical={str(T):len(joint_years(B.rain,B.TWL,T)) for T in (2,5,10)},n_years=NY,
             overwash_years=int((B.TWL>=CREST).groupby(B.index.year).any().sum()))
    # permutation test: pair the rain of one year with the waves and sea of another year (seasons kept, storms broken)
    perm=[]
    for _ in range(300):
        p=rng.permutation(YRS); r2=[]
        for y,y2 in zip(YRS,p):
            ry=B.rain[B.index.year==y]; ty=B.TWL[B.index.year==y2]
            n=min(len(ry),len(ty)); r2.append(pd.DataFrame({'rain':ry.values[:n],'TWL':ty.values[:n]},index=ry.index[:n]))
        P_=pd.concat(r2); perm.append(len(joint_years(P_.rain,P_.TWL,2)))
    out['perm_mean_2']=float(np.mean(perm)); out['perm_p_2']=float(np.mean(np.array(perm)>=out['empirical']['2']))
    # copula Monte Carlo on the two conditional samples
    mc={}
    for cv,ov in (('rain','TWL'),('TWL','rain')):
        s=B[cv]; pk=decluster(s,s.sort_values(ascending=False).iloc[int(9*NY)]); pk=sorted(sorted(pk,key=lambda t:-s[t])[:int(3*NY)])
        S=pd.DataFrame({cv:[s[t] for t in pk],ov:[B[ov].loc[t-pd.Timedelta('1D'):t+pd.Timedelta('1D')].max() for t in pk]},index=pk)
        u=stats.rankdata(S[cv])/(len(S)+1); v=stats.rankdata(S[ov])/(len(S)+1); cop=fit_copula(u,v)
        r={}
        for lab,ind in (('dep',False),('indep',True)):
            R_,T_,yr_=sim_set(S,cv,ov,len(S)/NY,cop,ind)
            r[lab]={str(T):float(len(np.unique(yr_[(R_>=rain_T[T])&(T_>=CREST)]))/NSIM) for T in (2,5,10)}
        r['copula']=str(cop.family).split('.')[-1]; r['rotation']=int(cop.rotation); r['tau']=float(stats.kendalltau(S[cv],S[ov])[0])
        mc[cv]=r
    out['mc']=mc
    # envelope of the two samples
    out['p_joint']={str(T):max(mc['rain']['dep'][str(T)],mc['TWL']['dep'][str(T)]) for T in (2,5,10)}
    out['p_joint_indep']={str(T):max(mc['rain']['indep'][str(T)],mc['TWL']['indep'][str(T)]) for T in (2,5,10)}
    res['beta_compound'][str(beta)]=out
    print(beta,out['empirical'],'perm',out['perm_mean_2'],out['perm_p_2'],'P',out['p_joint'],'indep',out['p_joint_indep'],flush=True)
# empirical list of compound storms at the central slope
tw=daily_twl(0.10); ev=[]
for t in both.index[both.rain>=rain_T[2]]:
    w=tw.loc[t-pd.Timedelta('1D'):t+pd.Timedelta('1D')]
    if w.max()>=CREST: ev.append(dict(day=str(t.date()),rain=float(both.rain[t]),twl=float(w.max()),tc=str(both.tc_name[t]) if both.tc_km[t]<500 else ''))
res['empirical_joint']=ev
json.dump(res,open(f'{OUT}/joint_stats.json','w'),indent=1,default=float)
pd.to_pickle(dict(daily=both,samples={k:v for k,v in SAMPLES.items() if not k.endswith('_fit')}),f'{OUT}/joint_daily.pkl')
print(json.dumps({k:res[k] for k in ('tau','tc','cond','rain_T_mm')},indent=1,default=float))
for k,v in res['chi'].items(): print(k,{u:(round(x['chi'],2),round(x['lmf'],1),[round(y,1) for y in x['lmf_ci']]) for u,x in v.items()})
print('empirical joint',ev)
