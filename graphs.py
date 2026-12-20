import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,ROOT)
from figs import FIG,OUT,INK
C1='#1d4ed8'; C2='#c2410c'; C3='#7c3aed'; GR='#6b7280'
def thr_fig():
    R=json.load(open(f'{OUT}/threshold.json'))
    rng=np.random.default_rng(1); N=200000
    fig=plt.figure(figsize=(6.6,4.9)); gs=fig.add_gridspec(2,2,height_ratios=[1.15,0.85]); ax=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[1,:]),fig.add_subplot(gs[0,1])]
    a=ax[0]
    for cx,col,lab in ((2.08,C2,'Solid fence'),(2.48,C3,'Fence + 0.40 m')):
        S=0.76+rng.normal(0,0.03,N)+rng.normal(0,0.055,N)+cx+rng.normal(0,0.015,N)-0.81-rng.normal(0,0.055,N)
        a.hist(S,bins=120,density=True,color=col,alpha=0.55,label=lab)
        lo,hi=np.percentile(S,[2.5,97.5]); a.axvspan(lo,hi,color=col,alpha=0.08)
        a.text(S.mean(),5.0,f'{S.mean():.2f} m\n({lo:.2f}–{hi:.2f})',ha='center',fontsize=7,color=col,weight='bold')
    a.set_xlabel('Surge needed to overtop, S* (m)'); a.set_ylabel('Probability density'); a.set_ylim(0,6.3)
    a.set_title('(a) Threshold S* with 95% range',loc='left',fontsize=8.6); a.legend(frameon=False,loc='upper left',fontsize=6.8,bbox_to_anchor=(0,0.78)); a.set_xlim(1.65,2.85)
    a=ax[1]
    items=[('Tide-fit error (on G)',0.055),('Tide error at surge peak',0.055),('G reading scatter',0.03),('Fence height reading',0.015)]
    y=np.arange(len(items))[::-1]
    a.barh(y,[1.96*v for _,v in items],color=C1,alpha=0.8,height=0.55); a.barh(y,[-1.96*v for _,v in items],color=C1,alpha=0.8,height=0.55)
    a.set_yticks(y); a.set_yticklabels([k for k,_ in items],fontsize=6.8); a.axvline(0,color=INK,lw=0.6)
    a.set_xlabel('Shift of S* (m), ±95% for each input alone'); a.set_title('(b) Contribution of each input to the uncertainty of S*',loc='left',fontsize=8.6); a.set_xlim(-0.13,0.13)
    a=ax[2]
    am=R['amp']; A_=[d['a'] for d in am]
    aa=np.linspace(0.43,1.0,50); Sf=0.76+(aa-1)*R['readings_tide']['mean']+2.08-aa*0.81
    a.plot(aa,Sf,color=C2,lw=1.6,label='Solid fence'); a.plot(aa,Sf+0.40,color=C3,lw=1.6,label='Fence + 0.40 m')
    a.axvline(0.43,color=GR,ls=':',lw=0.8); a.text(0.445,2.08,'ratio read on\n28 Oct (0.43)', fontsize=6.5,color=GR,va='bottom')
    a.axvline(1.0,color=GR,ls=':',lw=0.8); a.text(0.985,2.9,'Subic fit\n(used)', fontsize=6.5,color=GR,ha='right',va='top')
    a.set_xlabel('Campus tide ÷ Subic tide'); a.set_ylabel('S* (m)'); a.set_title('(c) S* if the campus tide is smaller',loc='left',fontsize=8.6); a.legend(frameon=False,fontsize=6.6,loc='lower left',bbox_to_anchor=(0.0,0.18))
    fig.tight_layout(h_pad=1.2,w_pad=1.5); fig.savefig(f'{FIG}/F_threshold.png'); plt.close(fig)
def checks_fig():
    fig,ax=plt.subplots(1,3,figsize=(6.6,2.7),gridspec_kw={'width_ratios':[1.15,1,1]})
    a=ax[0]
    rows=[('Canteen depth',0.969,0.860,0.995,0.957,0.990),('Gate 1*',0.877,0.477,0.966,0.826,0.919),('Gate 2*',0.957,0.866,0.991,0.938,0.970),
          ('Gate N*',0.882,0.568,0.969,0.849,0.936),('Total outflow',0.978,0.928,0.992,0.970,0.984)]
    for i,(n,v,lo,hi,jl,jh) in enumerate(rows[::-1]):
        a.plot([lo,hi],[i,i],color=C1,lw=2.2,solid_capstyle='butt'); a.plot([jl,jh],[i-0.22,i-0.22],color=C2,lw=2.2,solid_capstyle='butt')
        a.plot(v,i,'o',color=INK,ms=4); a.text(1.0,i,f'{v:.3f}',va='center',fontsize=6.8)
    a.set_yticks(range(5)); a.set_yticklabels([r[0] for r in rows[::-1]],fontsize=7); a.axvline(0.85,color=GR,ls='--',lw=0.8)
    a.set_xlim(0.4,1.06); a.set_xlabel('NSE (dot = fitted value)'); a.set_title('(a) Calibration fit',loc='left')
    a.plot([],[],color=C1,lw=2.2,label='95% bootstrap'); a.plot([],[],color=C2,lw=2.2,label='jackknife range'); a.legend(frameon=False,fontsize=6.3,loc='lower left')
    a=ax[1]
    P=json.load(open(f'{OUT}/h7_predictions.json'))
    model={(0.76,2.5,0):137919,(0.76,2.5,1):3125,(0.76,3.0,0):487863,(0.76,3.0,1):185755,(0.63,2.0,0):6970,(0.63,2.5,0):222572,(0.63,2.5,1):24859,(0.89,2.5,0):71939}
    for p in P:
        k=(p['G'],p['S'],p['wall']); x=p['free_weir_m3']; yv=model[k]
        a.loglog(x,yv,'s' if p['wall'] else 'o',color=C3 if p['wall'] else C2,ms=4.5)
    xx=np.array([1e3,1e6]); a.plot(xx,xx,color=GR,lw=0.8); a.fill_between(xx,xx*0.9,xx*1.1,color=GR,alpha=0.15)
    a.set_xlabel('Algebraic weir balance (m³)'); a.set_ylabel('Simulated sea inflow (m³)'); a.set_title('(b) H7 weir balance',loc='left')
    a.plot([],[],'o',color=C2,label='Solid fence'); a.plot([],[],'s',color=C3,label='Fence + 0.40 m'); a.fill_between([],[],[],color=GR,alpha=0.15,label='±10%')
    a.legend(frameon=False,fontsize=6.2,loc='lower right'); a.annotate('3.0 m surge:\n−10.5%',(544954,487863),xytext=(1.3e3,1.5e5),fontsize=6.3,arrowprops=dict(arrowstyle='-',lw=0.5,color=GR))
    a=ax[2]
    from lib import load_engine
    g=load_engine(); D=np.array([5,10,15,20,30,60.0])
    Q=[g['rational_peak'](float(g['ridf_intensity'](25,d)))[0] if isinstance(g['rational_peak'](float(g['ridf_intensity'](25,d))),tuple) else g['rational_peak'](float(g['ridf_intensity'](25,d))) for d in D]
    a.plot(D,Q,'o-',color=C1,ms=3.5,lw=1.4,label='Rational, 25-yr'); a.axhline(0.387,color=C2,lw=1.4,label='Simulated 0.387 m³/s')
    a.set_xlabel('Storm duration D (min)'); a.set_ylabel('Peak discharge (m³/s)'); a.set_title('(c) Peak cross-check',loc='left'); a.legend(frameon=False,fontsize=6.2,loc='upper right')
    fig.tight_layout(w_pad=0.8); fig.savefig(f'{FIG}/F_checks.png'); plt.close(fig); return Q
def tide_fig():
    from lib import load_engine
    g=load_engine()
    df=pd.read_csv(ROOT+'/subic.csv',skiprows=[1]); t=pd.to_datetime(df['time'].str.replace('Z','')); eta=df['sea_level'].to_numpy(float)/1000
    ho=(t>='2026-08-12')&(t<'2026-08-17')
    Tf=g['fit_tide'](t[~ho].reset_index(drop=True),eta[~ho.to_numpy()])
    mean=Tf.get('mean_m',np.nanmean(eta[~ho.to_numpy()]))
    full=pd.date_range(t.min(),t.max(),freq='h'); s_obs=pd.Series(eta-mean,index=t).reindex(full)
    e_full=g['tide_series_m'](Tf,(full-Tf['epoch']).total_seconds().to_numpy(),start=Tf['epoch'])
    e_obs=g['tide_series_m'](Tf,(t-Tf['epoch']).dt.total_seconds().to_numpy(),start=Tf['epoch'])
    r=(eta-mean)-e_obs; k=ho.to_numpy()&np.isfinite(eta); o=(eta-mean)[k]; rr=r[k]
    nse=1-np.sum(rr**2)/np.sum((o-o.mean())**2); rmse=np.sqrt(np.mean(rr**2))
    fig,(ax,bx)=plt.subplots(2,1,figsize=(6.6,3.5),sharex=True,gridspec_kw={'height_ratios':[2.6,1]})
    for a in (ax,bx): a.axvspan(pd.Timestamp('2026-08-12'),pd.Timestamp('2026-08-17'),color='#e5e7eb',zorder=0)
    ax.plot(full,s_obs.values,color=INK,lw=1.0,label='Observed hourly sea level, Subic (UHSLC 382); gaps = missing data')
    ax.plot(full,e_full,color=C1,lw=0.9,ls='--',label='Harmonic fit: M2, S2, K1, O1, N2, Q1')
    ax.text(pd.Timestamp('2026-08-14 12:00'),1.12,'hold-out days\n(not used in the fit)',ha='center',va='top',fontsize=6.8,color=GR)
    ax.set_ylabel('Sea level about mean (m)'); ax.legend(frameon=False,fontsize=6.8,loc='lower center',ncol=2,bbox_to_anchor=(0.5,1.0)); ax.set_ylim(-0.85,1.2); ax.grid(axis='y',alpha=0.25)
    sr=pd.Series(r,index=t).reindex(full)
    bx.plot(full,sr.values,color=GR,lw=0.8); bx.axhline(0,color=INK,lw=0.5); bx.set_ylabel('Residual (m)'); bx.set_ylim(-0.17,0.17)
    import matplotlib.dates as mdates; bx.xaxis.set_major_locator(mdates.DayLocator(interval=4)); bx.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.tight_layout(h_pad=0.4); fig.savefig(f'{FIG}/F_tide.png'); plt.close(fig)
    return dict(nse=float(nse),rmse=float(rmse),maxres=float(np.nanmax(np.abs(r))))
if __name__=='__main__':
    thr_fig(); print(checks_fig()); print('rmse',tide_fig())
