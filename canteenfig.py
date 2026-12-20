import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figure: the canteen reservoir law (Proposition 6) against the cellular automaton
import json,pickle,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT)
from canteen_law import peak_depth,ZS,GY,GX,z as zc,k as K0,V_of
from lib import load_engine
OUT=ROOT+'/out'; FIG=ROOT+'/fig'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.titlesize':7.8,'axes.titlelocation':'left','axes.spines.top':False,
                     'axes.spines.right':False,'savefig.dpi':300,'legend.fontsize':6.2,'xtick.labelsize':6.8,'ytick.labelsize':6.8})
INK='#1f2933'; GRID='#e5e7eb'; BLUE='#1f5fae'; RED='#b91c1c'; ORANGE='#c2410c'
L=json.load(open(f'{OUT}/canteen_law.json')); Ac,a_,b_=L['Ac'],L['a'],L['b']; TST=json.load(open(f'{OUT}/canteen_test.json'))['cases']
F=pickle.load(open(f'{OUT}/canteen_law_fit.pkl','rb'))
ridf=load_engine()['ridf_depth_mm']; ip=lambda T: float(ridf(T,10.0))*6/3.6e6
fig,(a,b,c)=plt.subplots(1,3,figsize=(6.8,2.6),layout='constrained')
h=F['HH']; q=F['QS']; i=np.random.default_rng(1).choice(len(h),min(900,len(h)),replace=False)
a.scatter(h[i]*100,q[i]*1000,s=3,color='#9ccbe6',lw=0,alpha=0.8,label='cellular automaton, 4 storms')
hx=float(np.percentile(h,99.5))*1.1; hh=np.linspace(0.0005,hx,100); a.plot(hh*100,a_*hh**b_*1000,color=BLUE,lw=1.5,label=f'fitted law, exponent {b_:.2f}')
a.set_xlabel('Water above the spill crest (cm)'); a.set_ylabel('Spill onto the canteen floor (L/s)'); a.set_xlim(0,hx*100); a.set_ylim(0,max(a_*hx**b_*1000,float(np.percentile(q,99.5))*1000)*1.15)
a.grid(color=GRID,lw=0.5); a.legend(loc='upper left',frameon=False); a.set_title('(a) How the full canteen spills')
sill=ZS-zc[GY,GX]
ii=np.linspace(60,300,120)
b.axhspan(0,sill,color='#eef2f7',lw=0); b.text(295,0.04,f'sill depth {sill:.2f} m: strip floor\nto the canteen floor',fontsize=6.0,color='#52606d',va='center',ha='right')
b.plot(ii,[peak_depth(x/3.6e6,Ac,a_,b_) for x in ii],color=BLUE,lw=1.5,label='law (Proposition 6)')
b.plot([r['i_mm_h'] for r in L['rows']],[r['ca'] for r in L['rows']],'o',ms=4,color=INK,label='CA, storms used to fit',zorder=5)
nt=[cc for cc in TST if cc['name'] in ('T5','T50','T200')]
b.plot([ip(cc['T'])*3.6e6 for cc in nt],[cc['ca'] for cc in nt],'D',ms=4,mfc='white',mec=ORANGE,mew=1.2,label='CA, new storms (5, 50, 200-yr)',zorder=6)
for r in L['rows']: b.annotate(f"{r['T']}-yr",(r['i_mm_h'],r['ca']),xytext=(0,6),textcoords='offset points',fontsize=5.6,ha='center')
b.set_xlabel('Peak 10-min rain intensity (mm/h)'); b.set_ylabel('Peak depth in the canteen (m)'); b.set_ylim(0,0.40); b.set_xlim(60,300)
b.grid(color=GRID,lw=0.5); b.legend(loc='upper left',frameon=False,fontsize=5.9); b.set_title('(b) Peak depth against rain')
kk=np.linspace(1,60,120)
i25=ip(25)
c.plot(kk,[peak_depth(i25,Ac,a_,b_,kk=x/3600) for x in kk],color=BLUE,lw=1.5,label='law, 25-year storm')
for cc in TST:
    if cc['T']==25 and cc.get('catch') is None:
        c.plot(cc['k_per_h'],cc['ca'],'D',ms=4,mfc='white',mec=ORANGE,mew=1.2,zorder=6)
        c.annotate(f"{cc['Q_out_at_peak_Ls']:.0f} L/s",(cc['k_per_h'],cc['ca']),xytext=(5,4),textcoords='offset points',fontsize=5.6)
c.plot([],[],'D',ms=4,mfc='white',mec=ORANGE,mew=1.2,label='CA, larger outlets')
d25=[r['ca'] for r in L['rows'] if r['T']==25][0]; c.plot(L['k_per_h'],d25,'o',ms=4,color=INK,label='present outlet')
c.annotate(f"{K0*V_of(zc[GY,GX]+d25)*1000:.0f} L/s",(L['k_per_h'],d25),xytext=(-14,-13),textcoords='offset points',fontsize=5.6)
c.axhline(sill,color='#52606d',lw=0.6,ls=':'); c.text(59,sill+0.01,'sill',fontsize=6.0,ha='right',color='#52606d')
c.set_xlabel('Outlet rate k (per hour)'); c.set_ylabel('Peak depth in the canteen (m)'); c.set_ylim(0,0.40); c.set_xlim(0,60)
c.grid(color=GRID,lw=0.5); c.legend(loc='lower left',frameon=False,fontsize=5.9); c.set_title('(c) Larger outlet, 25-year storm')
fig.savefig(f'{FIG}/F_canteen.png'); plt.close(fig); print('ok')
