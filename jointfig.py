import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figures for Section 3.14: (A) rain, waves and sea level arrive together; (B) total water level at the east fence;
# (D) fence design and Sobol indices
import json,pickle,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
import sys; sys.path.insert(0,ROOT+'/hazard'); from twl import runup,G0,C0
OUT=ROOT+'/out'; FIG=ROOT+'/fig'; H=ROOT+'/hazard'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.titlesize':7.8,'axes.titlelocation':'left','axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':300,'legend.fontsize':6.4,'xtick.labelsize':6.8,'ytick.labelsize':6.8})
INK='#1f2933'; GRID='#e5e7eb'; RED='#b91c1c'; BLUE='#1f5fae'; GREY='#9aa5b1'
CREST=G0+C0
J=json.load(open(f'{OUT}/joint_stats.json')); TW=json.load(open(f'{OUT}/twl.json')); RD=json.load(open(f'{OUT}/risk_design.json')); ST=json.load(open(f'{OUT}/storms.json'))
dd=pd.read_pickle(f'{OUT}/joint_daily.pkl')['daily']
# ---------------------------------------------------------------- Figure A
fig,(a,b)=plt.subplots(1,2,figsize=(6.6,3.0),layout='constrained',gridspec_kw=dict(width_ratios=[1.15,1]))
tc=dd.tc_km<500
a.scatter(dd.rain[~tc].clip(lower=0.3),dd.TWL[~tc],s=2.2,color=GREY,alpha=0.35,lw=0,label='other days',rasterized=True)
a.scatter(dd.rain[tc].clip(lower=0.3),dd.TWL[tc],s=6,color=BLUE,alpha=0.75,lw=0,label='typhoon within 500 km',rasterized=True)
r2=J['rain_T_mm']['2']
a.axhline(CREST,color=RED,lw=1.1,xmax=0.83); a.text(0.35,CREST+0.07,'fence crest 2.84 m',color=RED,fontsize=6.4,bbox=dict(fc='white',ec='none',pad=0.4,alpha=0.85))
a.axhline(G0,color=RED,lw=0.7,ls=':'); a.text(0.35,G0+0.07,'foot of the fence 0.76 m',color=RED,fontsize=6.2,bbox=dict(fc='white',ec='none',pad=0.4,alpha=0.85))
a.axvline(r2,color=INK,lw=0.7,ls='--'); a.text(r2*1.06,0.05,f'2-year\ndaily rain\n{r2:.0f} mm',fontsize=6.0,color=INK,va='bottom')
LBL=[('2025-11-10','Uwan 2025',(30,3.95),'center'),('2024-10-24','Kristine 2024',(330,3.75),'left'),('2010-10-19','Juan 2010',(330,3.42),'left'),('2011-09-27','Pedring 2011',(330,3.12),'left'),('2018-09-15','Ompong 2018',(330,2.62),'left')]
for day,txt,(xt,yt),ha in LBL:
    t=pd.Timestamp(day,tz='Asia/Manila'); w=dd.loc[t-pd.Timedelta('1D'):t+pd.Timedelta('1D')]; j=w.TWL.idxmax(); x=dd.rain[t]; y=w.TWL.max()
    a.annotate(txt,(x,dd.TWL[t]),xytext=(xt,yt),fontsize=5.9,color=INK,ha=ha,va='center',arrowprops=dict(arrowstyle='-',lw=0.45,color='#52606d',shrinkA=0,shrinkB=1.5))
a.set_xscale('log'); a.set_xlim(0.3,2500); a.set_ylim(-0.1,4.15); a.set_xticks([1,10,100]); a.set_xticklabels(['1','10','100'])
a.set_xlabel('Daily rain at Sta. Cruz, NASA POWER (mm)'); a.set_ylabel('Highest total water level at the fence (m)')
a.grid(color=GRID,lw=0.5); a.legend(loc='upper left',frameon=False,markerscale=2.2)
a.set_title('(a) Daily rain against total water level (slope 0.10)')
pairs=[('rain-H0','rain and waves',BLUE,'-',1.0),('rain-TWL','rain and total water level','#7c3aed','--',1.0),('rain-zd','rain and storm tide','#0f766e','-.',1.18),('zd-H0','storm tide and waves','#b45309',':',0.84)]
us=[0.95,0.98,0.99]
for k,lb,col,ls,off in pairs:
    v=J['chi'][k]; y=[v[str(x)]['lmf'] for x in us]; lo=[v[str(x)]['lmf_ci'][0] for x in us]; hi=[v[str(x)]['lmf_ci'][1] for x in us]
    xs=[100*(1-x) for x in us]
    b.fill_between(xs,lo,hi,color=col,alpha=0.10,lw=0); b.plot(xs,y,ls=ls,color=col,lw=1.4,marker='o',ms=3)
    b.text(5.9,y[0]*off,lb,fontsize=5.9,color=col,ha='right',va='center')
b.axhline(1,color=INK,lw=0.8); b.text(1.0,1.13,'independent drivers',fontsize=6.0,ha='right')
b.set_xscale('log'); b.set_yscale('log'); b.set_xlim(14,0.9); b.set_ylim(0.8,50)
b.set_xticks([5,2,1]); b.set_xticklabels(['5%\n18 days/yr','2%\n7 days/yr','1%\n4 days/yr']); b.minorticks_off()
b.set_yticks([1,2,5,10,20,50]); b.set_yticklabels(['1','2','5','10','20','50'])
b.set_xlabel('Days counted as extreme for each driver'); b.set_ylabel('Joint extremes relative to independence (×)')
b.grid(color=GRID,lw=0.5); b.set_title('(b) Likelihood multiplication factor, 90% range')
fig.savefig(f'{FIG}/F_drivers.png'); plt.close(fig)
# ---------------------------------------------------------------- Figure B
D=pd.read_pickle(f'{H}/twl_hourly.pkl'); D.index=D.index.tz_convert('Asia/Manila')
fig,(a,b,c)=plt.subplots(1,3,figsize=(6.8,2.75),layout='constrained',gridspec_kw=dict(width_ratios=[1.05,1.1,1.0]))
w=D.loc['2025-11-08 12:00':'2025-11-11 12:00']
hrs=(w.index-w.index[0])/pd.Timedelta('1h')
a.plot(hrs,w.zd,color=INK,lw=1.3,label='storm tide (Subic)')
for bb,col,ls in ((0.05,'#9ccbe6','-'),(0.075,'#4f9bd6','-'),(0.10,'#1f5fae','-')):
    R2,_,_=runup(w.Hs.values,w.Tp.values,w.Dir.values,bb); a.plot(hrs,w.zd.values+R2,color=col,lw=1.2,ls=ls,label=f'storm tide + run-up, slope {bb:g}')
a.axhline(CREST,color=RED,lw=1.0); a.text(1,CREST+0.08,'crest',color=RED,fontsize=6.2)
a.axhline(G0,color=RED,lw=0.7,ls=':'); a.text(1,G0+0.08,'foot',color=RED,fontsize=6.2)
a.set_xticks([12,36,60]); a.set_xticklabels(['9 Nov','10 Nov','11 Nov']); a.set_xlim(0,72); a.set_ylim(-0.6,5.6)
a.set_ylabel('Water level above mean sea level (m)'); a.grid(color=GRID,lw=0.5); a.legend(loc='upper left',frameon=False,fontsize=5.6,handlelength=1.6,borderaxespad=0.2)
a.set_title('(a) Typhoon Uwan, November 2025')
cols=['#c6dbef','#9ccbe6','#4f9bd6','#1f5fae','#0b2e6b']
T=np.logspace(np.log10(1.05),np.log10(500),200)
for (bb,v),col in zip(TW['beta'].items(),cols):
    p=v['gev']; y=stats.genextreme.isf(1/T,*p); b.plot(T,y,color=col,lw=1.3); b.text(520,y[-1],f'{float(bb):g}',fontsize=6.0,va='center',color=INK)
am=np.sort(np.array(list(TW['beta']['0.1']['amax'].values()))); n=len(am); pp=(np.arange(1,n+1)-0.44)/(n+0.12)
b.plot(1/(1-pp),am,'o',ms=2.8,color='#0b2e6b',zorder=5)
b.axhspan(2.71,2.97,color='#fecaca',alpha=0.6,lw=0); b.axhline(CREST,color=RED,lw=1.0)
b.text(30,2.52,'fence crest\n(95%: 2.71–2.97 m)',color=RED,fontsize=5.9,ha='center',va='top')
b.text(520,5.35,'slope',fontsize=6.0)
b.set_xscale('log'); b.set_xlim(1,900); b.set_ylim(1.4,5.6); b.set_xticks([1,2,5,10,25,100,500]); b.set_xticklabels(['1','2','5','10','25','100','500']); b.minorticks_off()
b.set_xlabel('Return period (years)'); b.set_ylabel('Annual highest total water level (m)'); b.grid(color=GRID,lw=0.5)
b.set_title('(b) How often each level recurs')
bs=np.array([float(x) for x in TW['beta']]); rp=np.array([min(TW['beta'][x]['rp_crest'],1e4) for x in TW['beta']])
lo=np.array([TW['beta'][x]['rp_crest_ci'][0] for x in TW['beta']]); hi=np.array([min(TW['beta'][x]['rp_crest_ci'][1],1e4) for x in TW['beta']])
c.fill_between(bs,lo,hi,color='#9ccbe6',alpha=0.45,lw=0); c.plot(bs,rp,'o-',color=BLUE,lw=1.4,ms=3)
c.set_yscale('log'); c.set_ylim(0.8,3000); c.set_xlim(0.045,0.155)
c.set_yticks([1,10,100,1000]); c.set_yticklabels(['1','10','100','1,000']); c.minorticks_off()
for r in ST:
    if r['beta_star'] and r['beta_star']<0.12 and r['local'] in ('Uwan','Kristine','Paeng','Juan','Ompong','Emong'):
        c.axvline(r['beta_star'],color=INK,lw=0.5,ls=':',ymax=0.62)
        c.text(r['beta_star'],60 if r['local'] not in ('Kristine','Juan') else 150,f"{r['local']}",rotation=90,fontsize=5.5,ha='center',va='bottom',color='#3e4c59',
               bbox=dict(fc='white',ec='none',pad=0.2,alpha=0.85))
c.set_xlabel('Beach slope in front of the fence'); c.set_ylabel('Return period of waves over the crest (years)')
c.grid(color=GRID,lw=0.5); c.set_title('(c) The beach slope decides')
fig.savefig(f'{FIG}/F_runup.png'); plt.close(fig)
# ---------------------------------------------------------------- Figure D
fig,(a,b)=plt.subplots(1,2,figsize=(6.4,2.6),layout='constrained',gridspec_kw=dict(width_ratios=[1,1.05]))
cr=pd.DataFrame(RD['crest'])
for slr,col,ls in ((0.0,'#1f5fae','-'),(0.2,'#7c3aed','--'),(0.5,RED,'-.')):
    s=cr[(cr['T']==100)&(cr.slr==slr)]; a.plot(s.beta,s.raise_m,color=col,ls=ls,lw=1.4,marker='o',ms=3,label=f'100-year storm, sea +{slr:g} m')
s=cr[(cr['T']==10)&(cr.slr==0.0)]; a.plot(s.beta,s.raise_m,color=GREY,lw=1.2,marker='s',ms=2.6,label='10-year storm, today')
a.axhline(0.40,color=INK,lw=0.6,ls=':'); a.text(0.153,0.30,'0.40 m wall of Scenario B',fontsize=6.0,ha='right')
a.set_xlabel('Beach slope in front of the fence'); a.set_ylabel('Raise of the crest needed (m)'); a.set_ylim(0,2.8)
a.grid(color=GRID,lw=0.5); a.legend(loc='upper left',frameon=False,fontsize=6.0); a.set_title('(a) Crest that keeps the 2% run-up out')
S=RD['sobol']; nm=S['names']; y=np.arange(len(nm))[::-1]
b.barh(y+0.18,S['log10_rp']['ST'],height=0.34,color=BLUE,label='total effect, return period')
b.barh(y-0.18,S['margin100']['ST'],height=0.34,color='#9ccbe6',label='total effect, 100-year level')
for yy,v in zip(y,S['log10_rp']['ST']): b.text(v+0.015,yy+0.18,f'{v:.2f}',va='center',fontsize=6.0)
b.set_yticks(y); b.set_yticklabels(nm); b.set_xlim(0,1.05); b.set_xlabel('Sobol index (share of the variance)')
b.legend(loc='lower right',frameon=False,fontsize=6.0); b.grid(axis='x',color=GRID,lw=0.5); b.set_title('(b) What drives the uncertainty')
fig.savefig(f'{FIG}/F_design.png'); plt.close(fig)
print('ok')
