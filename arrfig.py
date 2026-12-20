import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
from scipy import ndimage as ndi
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
D=pickle.load(open(ROOT+'/out/arrival.pkl','rb')); A_=D['arr']; t=D['t']; qs=D['q_surge']
t0=float(t[np.argmax(qs>0)]); dom=figs.dom; M=figs.M; ev=figs.ev
lab,nb=ndi.label(M['building'])
cent=ndi.center_of_mass(M['building'],lab,range(1,nb+1))
big=[i for i in range(nb) if (lab==i+1).sum()>=25]
order=sorted(big,key=lambda i:(round(cent[i][1]/20),cent[i][0]))   # west to east, north to south
ids={o+1:k+1 for k,o in enumerate(order)}
rows=[]
for b in [o+1 for o in order]:
    ring=ndi.binary_dilation(lab==b,iterations=1)&dom&~M['building']
    r={}
    for k in ('t15','t50'):
        tt=A_[k][ring]; tt=np.where(tt<0,np.inf,tt)
        med=np.median(tt)
        r[k]=None if not np.isfinite(med) else (med-t0)/60
    rows.append((ids[b],r['t15'],r['t50'],int((lab==b).sum())))
rows.sort()
json.dump(dict(t0_min=t0/60,rows=rows,
   frac15_10=float(((A_['t15'][ev]>=0)&(A_['t15'][ev]<=t0+600)).mean()*100),frac50_30=float(((A_['t50'][ev]>=0)&(A_['t50'][ev]<=t0+1800)).mean()*100),
   frac50_60=float(((A_['t50'][ev]>=0)&(A_['t50'][ev]<=t0+3600)).mean()*100),before15=float(((A_['t15'][ev]>=0)&(A_['t15'][ev]<t0)).mean()*100)),open(ROOT+'/out/arrival.json','w'),indent=1)
B=[-1e9,0,10,20,30,45,60,1e9]; C=['#7c3aed','#7f1d1d','#dc2626','#f97316','#fbbf24','#fde68a','#fef9c3']
L=['before the sea arrives (rain)','0–10 min','10–20 min','20–30 min','30–45 min','45–60 min','> 60 min']
fig,axs=plt.subplots(1,2,figsize=(6.8,3.0),layout='constrained')
for ax,k,tt in ((axs[0],'t15','(a) Depth passes 0.15 m (above the ankle)'),(axs[1],'t50','(b) Depth passes 0.50 m (thigh-deep)')):
    m=A_[k]; mm=np.where(m<0,np.nan,(m-t0)/60); mm=np.where((m>=0)&(m<t0),-1,mm)
    figs.base(ax,ground=False); never=dom&~M['building']&(m<0); figs.img(ax,never,'#ffffff',1.5)
    ax.imshow(np.ma.masked_invalid(np.where(dom&~M['building'],mm,np.nan)),cmap=ListedColormap(C),norm=BoundaryNorm(B,len(C)),extent=figs.ext,interpolation='nearest',zorder=2)
    figs.top(ax,labels=False,small=True)
    for b in [o+1 for o in order]:
        y,x=cent[b-1]; ax.text((x+.5)*figs.dx,(y+.5)*figs.dx,f'B{ids[b]}',ha='center',va='center',fontsize=5.8,color='white',weight='bold',zorder=9)
    ax.set_title(tt,loc='left',fontsize=7.8)
fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(C,L)]+[Patch(fc='#ffffff',ec='#9ca3af',lw=0.5,label='never reaches this depth')],loc='outside lower center',ncol=4,frameon=False,fontsize=6.4,title='Time after the sea first overtops the fence (2.5 m surge, solid fence)',title_fontsize=6.6)
fig.savefig(ROOT+'/fig/F_arrival.png')
for r in rows: print(r)
print(json.load(open(ROOT+'/out/arrival.json'))['t0_min'])
