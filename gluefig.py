import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
from matplotlib.colors import ListedColormap,BoundaryNorm
F=pickle.load(open(ROOT+'/out/glue_fields.pkl','rb')); S=json.load(open(ROOT+'/out/glue_scores.json'))
figs.setgeo('measured')     # the ensemble's campus runs use the measured canteen section
ev=figs.ev; A=figs.A; dom=figs.dom; M=figs.M
H=np.array([f['h_max'] for f in F]); n=len(F)
p15=(H>0.05).mean(0); p30=(H>0.10).mean(0)
depth=[float(h[ev].max()) for h in H]; area=[float((h[ev]>0.01).sum()*A) for h in H]; a15=[float((h[ev]>0.15).sum()*A) for h in H]
acc=[r for r in S['res'] if r['worst']>=0.90]
res=dict(n_sets=len(S['res']),n_accepted=len(acc),n_used=n,nse_mean_range=[min(r['mean'] for r in acc),max(r['mean'] for r in acc)],
         depth=[min(depth),float(np.median(depth)),max(depth)],area=[min(area),float(np.median(area)),max(area)],a15=[min(a15),float(np.median(a15)),max(a15)],
         ref_depth=json.load(open(ROOT+'/out/rain_scen.json'))['Baseline']['depth'],ref_area=json.load(open(ROOT+'/out/rain_scen.json'))['Baseline']['inund'],cells_p05_all=float((p15[ev]>=1).sum()*A),cells_p05_mid=float(((p15[ev]>0)&(p15[ev]<1)).sum()*A),cells_p10_all=float((p30[ev]>=1).sum()*A),cells_p10_mid=float(((p30[ev]>0)&(p30[ev]<1)).sum()*A),
         param_ranges={nm:[min(r['x'][i] for r in acc),max(r['x'][i] for r in acc)] for i,nm in enumerate(S['names'])})
json.dump(res,open(ROOT+'/out/glue.json','w'),indent=1); print(res)
fig,axs=plt.subplots(1,2,figsize=(6.7,2.6),layout='constrained')
cm=ListedColormap(['#e0ecf8','#9ccbe6','#4f9bd6','#1f5fae']); nm=BoundaryNorm([0.001,0.25,0.5,0.75,1.0001],4)
for ax,p,t in ((axs[0],p15,'(a) Chance the peak depth exceeds 0.05 m'),(axs[1],p30,'(b) Chance the peak depth exceeds 0.10 m')):
    figs.base(ax); im=ax.imshow(np.ma.masked_where(~dom|M['building']|(p<0.001),p),cmap=cm,norm=nm,extent=figs.ext,interpolation='nearest',zorder=2)
    figs.top(ax,labels=False,small=True); ax.set_title(t,loc='left',fontsize=7.6)
cb=fig.colorbar(im,ax=axs,shrink=0.8,ticks=[0.125,0.375,0.625,0.875]); cb.ax.set_yticklabels(['< 25%','25–50%','50–75%','> 75%'],fontsize=6.5)
fig.savefig(ROOT+'/fig/F_glue.png')
