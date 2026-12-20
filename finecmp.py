import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Cellular automaton on the 0.54 m grid against the 1.09 m grid: statistics and maps
import pickle,json,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
from matplotlib.colors import ListedColormap,BoundaryNorm
OUT=ROOT+'/out'; ev=figs.ev; A=figs.A; dom=figs.dom; M=figs.M
J=json.load(open(f'{OUT}/finegrid.json')) if os.path.exists(f'{OUT}/finegrid.json') else {}
R=json.load(open(f'{OUT}/results.json'))
def blk(a,f=np.mean): return f(f(a.reshape(60,2,100,2),axis=3),axis=1)
cases=[('rain','rain_only','fine_rain')]+([('s25','s25_fence','fine_s25')] if os.path.exists(f'{OUT}/fine_s25.pkl') else [])
res={}
for k,cn,fn in cases:
    figs.setgeo('measured' if k=='rain' else 'two_step'); ev=figs.ev   # rain: measured canteen section; surge: first survey's strip
    C=pickle.load(open(f'{OUT}/{cn}.pkl','rb')); F=pickle.load(open(f'{OUT}/{fn}.pkl','rb'))
    hc=C['h_max']; hf=blk(F['h_max']); m=ev
    a,b=hc[m],hf[m]; wa,wb=a>0.01,b>0.01; ta,tb=a>0.15,b>0.15
    hzc=C['hazard_max'][m]>0.5; hzf=blk(F['hazard_max'],np.max)[m]>0.5
    csi=lambda x,y: float((x&y).sum()/max((x|y).sum(),1))
    fe=F['ev']; Af=A/4
    res[k]=dict(coarse=dict(depth=float(a.max()),inund=float(wa.sum()*A),mean=float(a.mean()),haz=float(hzc.sum()*A)),
                fine=dict(depth=float(F['h_max'][fe].max()),inund=float((F['h_max'][fe]>0.01).sum()*Af),mean=float(F['h_max'][fe].mean()),haz=float((F['hazard_max'][fe]>0.5).sum()*Af)),
                rmse=float(np.sqrt(np.mean((a-b)**2))),r=float(np.corrcoef(a,b)[0,1]),bias=float((b-a).mean()),csi_wet=csi(wa,wb),csi_15=csi(ta,tb),csi_haz=csi(hzc,hzf) if (hzc|hzf).any() else None)
    if k in J: res[k]['fine']['sea']=J[k]['sea']; res[k]['coarse']['sea']=R[cn]['sea']
    print(k,res[k])
json.dump(res,open(f'{OUT}/finecmp.json','w'),indent=1)
# maps: coarse vs fine depth, rain only (and surge if available)
n=len(cases); fig,axs=plt.subplots(n,2,figsize=(6.8,2.75*n),layout='constrained',squeeze=False)
B,Cc=figs.DEPTH_B,figs.DEPTH_C; cm=ListedColormap(Cc); nm=BoundaryNorm(B,len(Cc))
for row,(k,cn,fn) in enumerate(cases):
    figs.setgeo('measured' if k=='rain' else 'two_step'); dom=figs.dom; M=figs.M
    domf=np.kron((dom&~M['building']).astype(int),np.ones((2,2),int)).astype(bool)
    C=pickle.load(open(f'{OUT}/{cn}.pkl','rb')); F=pickle.load(open(f'{OUT}/{fn}.pkl','rb'))
    lab='Rain only' if k=='rain' else '2.5 m surge + rain'
    for col,(h,msk,t) in enumerate(((C['h_max'],dom&~M['building'],f'({"ac"[row]}) {lab}, 1.09 m cells'),(F['h_max'],domf,f'({"bd"[row]}) {lab}, 0.54 m cells'))):
        ax=axs[row,col]; figs.base(ax)
        ax.imshow(np.ma.masked_where(~msk|(h<B[0]),h),cmap=cm,norm=nm,extent=figs.ext,interpolation='nearest',zorder=2)
        figs.top(ax,labels=False,small=True); ax.set_title(t,loc='left',fontsize=7.6)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=c,ec='#9ca3af',lw=0.4,label=l) for c,l in zip(Cc,figs.DEPTH_L)],loc='outside lower center',ncol=3,frameon=False,fontsize=6.6,title='Peak depth',title_fontsize=6.8)
fig.savefig(ROOT+'/fig/F_grid.png'); print('fig ok')
