import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figure: how often the sea reaches the campus threshold. (a) storm-tide return levels from the Subic record and COAST-RP
# against the storm tide that overtops the fence; (b) PAGASA forecast bands for Santa Cruz against the surge measured at Subic
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S=json.load(open(ROOT+'/out/subic_long.json')); C=json.load(open(ROOT+'/out/coastrp.json')); G=S['gev']
plt.rcParams.update({'font.size':7.4,'axes.titlesize':7.8,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False})
fig,(a,b)=plt.subplots(1,2,figsize=(6.8,3.3),layout='constrained',gridspec_kw=dict(width_ratios=[1.15,1]))
am=np.sort(np.array(S['amax']['values'])); n=len(am); pp=(np.arange(1,n+1)-0.44)/(n+0.12); Tp=1/(1-pp)
T=np.array(G['T'])
a.fill_between(T,G['lo'],G['hi'],color='#9ccbe6',alpha=0.5,lw=0,label='GEV fit, 95% range')
a.plot(T,G['rl'],color='#1f5fae',lw=1.6,label='GEV fit to Subic annual maxima')
a.plot(Tp,am,'o',ms=3.5,color='#0b2e6b',label=f'Subic annual maxima, {n} years')
for k,ls,lab in (('all_subic','--','COAST-RP at the Subic gauge'),('all_stacruz',':','COAST-RP 11 km from the campus')):
    c=C[k]; a.plot(c['T'][1:],c['rl'][1:],ls=ls,color='#6b7280',lw=1.3,label=lab)
a.axhspan(2.71,2.97,color='#fecaca',alpha=0.7,lw=0); a.axhline(2.84,color='#b91c1c',lw=1.4)
a.text(1.6,2.88,'fence overtopped: storm tide 2.84 m (95%: 2.71–2.97 m)',color='#b91c1c',fontsize=6.6)
a.axhline(2.34,color='#b91c1c',lw=1.0,ls='--'); a.text(1.6,2.38,'same, after 0.5 m of sea-level rise',color='#b91c1c',fontsize=6.6)
a.set_xscale('log'); a.set_xlim(1.5,1200); a.set_ylim(0.6,3.1); a.set_xticks([2,5,10,25,100,1000]); a.set_xticklabels(['2','5','10','25','100','1000']); a.minorticks_off()
a.set_xlabel('Return period (years)'); a.set_ylabel('Storm tide above 2026 mean sea level (m)'); a.grid(color='#e5e7eb',lw=0.5)
a.legend(loc='center right',fontsize=6.1,frameon=False,bbox_to_anchor=(1.0,0.46)); a.set_title('(a) Storm tide that recurs, against the fence threshold')
st=['Paeng 2022','Kristine 2024','Nika 2024','Pepito 2024','Emong 2025','Opong 2025','Paolo 2025','Ramil 2025','Uwan 2025']
band={'Paeng 2022':(1.0,2.0),'Kristine 2024':(1.0,2.0),'Nika 2024':(1.0,3.0),'Pepito 2024':(1.0,3.0),'Emong 2025':(1.0,3.0),'Opong 2025':(1.0,2.0),'Paolo 2025':(1.0,2.0),'Ramil 2025':(1.0,2.0),'Uwan 2025':(1.0,3.6)}
x=np.arange(len(st))
for i,s in enumerate(st):
    lo,hi=band[s]; b.add_patch(plt.Rectangle((i-0.3,lo),0.6,hi-lo,fc='#fde68a',ec='#b45309',lw=0.6))
    if hi>3.0: b.annotate('',xy=(i,3.75),xytext=(i,3.3),arrowprops=dict(arrowstyle='-|>',color='#b45309',lw=0.8))
    v=S['storms'][s]
    if v: b.plot(i,v['max_res'],'o',ms=4.5,color='#1f5fae',zorder=5)
b.axhline(2.03,color='#b91c1c',lw=1.2); b.text(len(st)-0.45,2.10,'S* = 2.03 m, spring high tide',color='#b91c1c',fontsize=6.2,ha='right',bbox=dict(fc='white',ec='none',pad=0.6,alpha=0.9),zorder=6)
b.axhline(1.80,color='#b91c1c',lw=0.9,ls='--'); b.text(len(st)-0.45,1.62,'S* = 1.80 m, highest tide of the year',color='#b91c1c',fontsize=6.2,ha='right',bbox=dict(fc='white',ec='none',pad=0.6,alpha=0.9),zorder=6)
b.set_xticks(x); b.set_xticklabels([s.replace(' ','\n') for s in st],fontsize=6.2); b.set_ylim(0,3.9); b.set_xlim(-0.6,len(st)-0.4)
b.set_ylabel('Surge (m)'); b.grid(axis='y',color='#e5e7eb',lw=0.5)
b.plot([],[],'s',ms=6,mfc='#fde68a',mec='#b45309',label='PAGASA forecast band, Santa Cruz'); b.plot([],[],'o',ms=4.5,color='#1f5fae',label='surge measured at Subic')
b.legend(loc='upper left',fontsize=6.2,frameon=False); b.set_title('(b) Forecast bands and measured surge, 2022–2025')
fig.savefig(ROOT+'/fig/F_sealevel.png',dpi=300); print('ok')
