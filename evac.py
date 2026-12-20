import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np
OUT=ROOT+'/out'
G=pickle.load(open(f'{OUT}/geom.pkl','rb')); ev=G['ev']; A=G['dx']**2
f=pickle.load(open(f'{OUT}/s25_fence_full.pkl','rb'))
t=f['t']; qs=f['q_surge']; st=f['storage']
i0=np.argmax(qs>0); ip=np.argmax(st); t0=t[i0]
s=st-st[i0]; pk=s[ip]
t50=(t[np.argmax(s>=0.5*pk)]-t0)/60; t90=(t[np.argmax(s>=0.9*pk)]-t0)/60
over=(qs>0).sum()*(t[1]-t[0])/60
gates=sum(np.trapezoid(q,t) for q in f['q_gates'].values()); outv=np.trapezoid(f['q_out'],t)
wet30=(f['h_max'][ev]>0.30).mean()*100; haz=(f['hazard_max'][ev]>0.5).mean()*100
r0=pickle.load(open(f'{OUT}/rain_full.pkl','rb')); rb=pickle.load(open(f'{OUT}/rain_gate2_blocked.pkl','rb'))
evm=pickle.load(open(f'{OUT}/geom_m.pkl','rb'))['ev']        # rain runs use the measured canteen section
d0=r0['h_max'][evm].max(); db=rb['h_max'][evm].max()
A20=lambda r:float((r['h_max'][evm]>0.2).sum()*A)
E={'g0':float(r0['h_max'][9,35]),'gb':float(rb['h_max'][9,35]),'a20_0':A20(r0),'a20_b':A20(rb),'t50':float(t50),'t90':float(t90),'over_min':float(over),'gate_share':float(100*gates/outv),'wet30_pct':float(wet30),'haz_pct':float(haz),'blocked_pct':float(100*(db-d0)/d0),'d0':float(d0),'db':float(db)}
json.dump(E,open(f'{OUT}/evac.json','w'),indent=1); print(E)
