import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); T,_,_=fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
Cw=1.7; dx=c.dx; A=dx*dx; G9=9.81
ep=g['east_perimeter_cells'](c)
# sea faces = perimeter faces (finite crest) of the east-perimeter cells
sea=[]; other=[]
for d in ('N','S','E','W'):
    cr=c.crest[d]; fin=c.domain&np.isfinite(cr)
    for y,x in zip(*np.where(fin)):
        if ep[y,x] and not c.masks['gates'][y,x]: sea.append(cr[y,x])
        else: other.append(cr[y,x])
sea=np.array(sea); other=np.array(other)
gate_cr=[]
for k in ('gate1','gate2','gateN'): gate_cr+=list(c.z[c.masks[k]])
gate_cr=np.array(gate_cr)
dom=c.domain; zc=c.z[dom]
def storage(H): return np.maximum(H-zc,0).sum()*A
Hs=np.linspace(zc.min(),zc.min()+6,1201); Vs=np.array([storage(h) for h in Hs])
def level(V): return np.interp(V,Vs,Hs)
rain_area=dom.sum()*A
def predict(G,S,wall):
    fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,G=G,S=S),t_ref,t_end)
    crest=sea+(0.40 if wall else 0.0)
    dt=5.0; ts=np.arange(0,t_end,dt)
    zs=np.array([fn(t) for t in ts])
    hs=np.maximum(zs[:,None]-crest[None,:],0)
    free=(np.minimum(Cw*hs**1.5,np.sqrt(G9*hs)*hs)*dx*dt).sum()
    V=storage(c.z[dom].min()); Vin=0.0; Vback=0.0
    for t,z in zip(ts,zs):
        H=level(V)
        h=np.maximum(z-crest,0); r=np.minimum(np.maximum(H-crest,0)/np.where(h>0,h,1),1)
        qin=(Cw*h**1.5*(1-r**1.5)**0.385*dx).sum()
        hb=np.maximum(H-crest,0); rb=np.minimum(np.maximum(z-crest,0)/np.where(hb>0,hb,1),1)
        qback=(Cw*hb**1.5*(1-rb**1.5)**0.385*dx).sum()
        qout=(Cw*np.maximum(H-other,0)**1.5*dx).sum()+(Cw*np.maximum(H-gate_cr,0)**1.5*dx).sum()
        qr=rain_fn(t)*rain_area*0.98
        V=max(V+(qin-qback-qout+qr)*dt,0); Vin+=qin*dt; Vback+=qback*dt
    return dict(G=G,S=S,wall=wall,free_weir_m3=float(free),tank_net_m3=float(Vin-Vback),tank_gross_m3=float(Vin),peak_stage=float(zs.max()-(c.z[ep].mean()-shift)))
cases=[(0.76,2.5,0),(0.76,2.5,1),(0.76,3.0,0),(0.76,3.0,1),(0.63,2.0,0),(0.63,2.5,0),(0.63,2.5,1),(0.89,2.5,0)]
out=[predict(*k) for k in cases]
json.dump(out,open('out/h7_predictions.json','w'),indent=1)
for o in out: print(o)
