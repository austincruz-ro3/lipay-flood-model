import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figure: peak depth from the cellular automaton and from LISFLOOD-FP 8.1 (same forcing; infiltration and canteen outlet off)
import pickle,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
fig,axs=plt.subplots(2,2,figsize=(6.8,5.5),layout='constrained')
B,C=figs.DEPTH_B,figs.DEPTH_C
for row,(case,lab) in enumerate((('rain','Rain only'),('s2.5','2.5 m surge + rain'))):
    figs.setgeo('measured' if case=='rain' else 'two_step')
    for col,(src,name) in enumerate(((f'lfca_{case}','cellular automaton'),(f'lf_{case}','LISFLOOD-FP 8.1'))):
        f=pickle.load(open(f'{ROOT}/out/{src}.pkl','rb')); ax=axs[row,col]; figs.base(ax); figs.water(ax,f,'depth'); figs.top(ax,labels=False,small=True)
        ax.set_title(f'({"abcd"[2*row+col]}) {lab}: {name}',loc='left',fontsize=7.6)
fig.legend(handles=[Patch(fc=c,ec='#9ca3af',lw=0.4,label=l) for c,l in zip(C,figs.DEPTH_L)],loc='outside lower center',ncol=3,frameon=False,fontsize=6.6,title='Peak depth',title_fontsize=6.8)
fig.savefig(ROOT+'/fig/F_lisflood.png'); print('ok')
