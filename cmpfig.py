import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
from matplotlib.colors import ListedColormap,BoundaryNorm,TwoSlopeNorm
def L(n): return pickle.load(open(f'{ROOT}/out/{n}.pkl','rb'))
res={}
fig,axs=plt.subplots(2,3,figsize=(6.8,4.0),layout='constrained')
for row,case,lab in ((0,'rain','Rain only'),(1,'s2.5','2.5 m surge + rain')):
    G=figs.setgeo('measured' if case=='rain' else 'two_step'); ev=G['ev']; A=figs.A; dom=figs.dom; M=figs.M
    ca=L(f'cmp_{case}_ca'); fv=L(f'cmp_{case}_fv')
    m={}
    for k,r in (('ca',ca),('fv',fv)):
        h=r['h_max']; hz=r['hazard_max']
        m[k]=dict(depth=float(h[ev].max()),inund=float((h[ev]>0.01).sum()*A),haz=float((hz[ev]>0.5).sum()*A),sea=float(r['V_sea']),out=float(r['V_out']),mass=float(r['mass_err_pct']),
                  mean_depth=float(h[ev].mean()))
    hc=ca['h_max']; hf=fv['h_max']; wet=ev&((hc>0.01)|(hf>0.01))
    d=hf-hc
    def csi(a,b): return float((a&b).sum()/max((a|b).sum(),1))
    thr=0.10 if case=='rain' else 0.30
    m['cmp']=dict(rmse=float(np.sqrt(np.mean(d[wet]**2))),mean_abs=float(np.mean(np.abs(d[wet]))),bias=float(np.mean(d[wet])),
                  csi_wet=csi(ev&(hc>0.01),ev&(hf>0.01)),csi_thr=csi(ev&(hc>thr),ev&(hf>thr)),thr=thr,
                  csi_haz=csi(ev&(ca['hazard_max']>0.5),ev&(fv['hazard_max']>0.5)) if case!='rain' else None,
                  fr_gt05=float((fv['fr_max'][ev&(hf>0.02)]>0.5).mean()*100),fr_gt1=float((fv['fr_max'][ev&(hf>0.02)]>1.0).mean()*100),
                  r=float(np.corrcoef(hc[wet],hf[wet])[0,1]))
    res[case]=m
    vmax=0.4 if case=='rain' else 2.0
    for col,(h,t) in enumerate(((hc,'CA'),(hf,'Full SWE solver'))):
        ax=axs[row,col]; figs.base(ax); hh=np.ma.masked_where(~dom|M['building']|(h<0.01),h)
        im=ax.imshow(hh,cmap='Blues',vmin=0,vmax=vmax,extent=figs.ext,interpolation='nearest',zorder=2); figs.top(ax,labels=False,small=True)
        ax.set_title(f'{lab}\n{t}: peak {h[ev].max():.2f} m',fontsize=7.0,loc='left')
    cb=fig.colorbar(im,ax=axs[row,1],shrink=0.85,pad=0.02); cb.set_label('peak depth (m)',fontsize=7); cb.ax.tick_params(labelsize=6.5)
    ax=axs[row,2]; figs.base(ax); lim=0.1 if case=='rain' else 0.4
    dd=np.ma.masked_where(~wet|M['building'],d)
    im2=ax.imshow(dd,cmap='RdBu_r',norm=TwoSlopeNorm(0,-lim,lim),extent=figs.ext,interpolation='nearest',zorder=2); figs.top(ax,labels=False,small=True)
    ax.set_title(f'Solver − CA\nRMSE {m["cmp"]["rmse"]:.3f} m',fontsize=7.0,loc='left')
    cb=fig.colorbar(im2,ax=ax,shrink=0.8,pad=0.01); cb.ax.tick_params(labelsize=6.5)
fig.savefig(ROOT+'/fig/F_codecompare.png'); json.dump(res,open(ROOT+'/out/cmp.json','w'),indent=1)
for k,v in res.items(): print(k,json.dumps(v))
