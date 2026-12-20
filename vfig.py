import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
R=json.load(open(ROOT+'/out/verify.json'))
fig,ax=plt.subplots(1,2,figsize=(6.6,2.6))
a=ax[0]
for w,col,lab in zip(R['wavefront'],('#9ca3af','#1d4ed8','#15803d'),('Δx = 2.17 m','Δx = 1.09 m (campus)','Δx = 0.54 m')):
    a.plot(w['x'],w['hm'],color=col,lw=1.3,label=lab)
w=R['wavefront'][1]; a.plot(w['x'],w['ha'],'k--',lw=1.0,label='exact')
a.set_xlim(0,140); a.set_xlabel('Distance x (m)'); a.set_ylabel('Depth (m)'); a.set_title('(a) Wave front, u = 0.2 m/s, n = 0.03, t = 600 s',loc='left',fontsize=8.2); a.legend(frameon=False,fontsize=6.5)
a=ax[1]
for k,col,lab in (('wavefront_fast','#c2410c','u = 0.6 m/s, n = 0.03'),('wavefront_lown','#7c3aed','u = 0.5 m/s, n = 0.01')):
    w=R[k]; a.plot(w['x'],w['hm'],color=col,lw=1.3,label=lab+' (model)'); a.plot(w['x'],w['ha'],'--',color=col,lw=0.9,label='exact')
a.set_xlim(0,400); a.set_xlabel('Distance x (m)'); a.set_ylabel('Depth (m)'); a.set_title('(b) Faster fronts: the known limitation',loc='left',fontsize=8.2); a.legend(frameon=False,fontsize=6.3)
fig.tight_layout(); fig.savefig(ROOT+'/fig/F_verify.png')
