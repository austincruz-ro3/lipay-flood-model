import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); P=g['Params']; sim=g['simulate']; R={}
def wall(z): return {d:np.full(z.shape,np.inf) for d in 'NSEW'}
# ---- 1. Hunter/Bates wave front over a flat frictional plane
def wavefront(dx,u=0.2,n=0.03,T=600.0,L=240.0):
    nx=int(round(L/dx)); z=np.zeros((3,nx)); p=P(dx=dx,dy=dx,n_manning=n,t_end=T,alpha=0.4,theta=0.9,h_wet=1e-4,record_dt=10.0)
    inlet=np.zeros(z.shape,bool); inlet[:,0]=True
    h0=lambda t:((7/3)*n**2*u**3*max(t,1e-9))**(3/7)
    q=lambda t:u*h0(t)*3*dx
    r=sim(z,p,crest=wall(z),inflow_fn=q,inlet_mask=inlet,gauge=(1,0))
    x=(np.arange(nx)+0.5)*dx
    ha=np.clip((7/3)*n**2*u**2*(u*T-x),0,None)**(3/7)          # Hunter et al. (2005): h = [(7/3) n² u² (ut − x)]^(3/7)
    hm=r.h_final[1]
    wet=ha>0
    rmse=float(np.sqrt(np.mean((hm-ha)**2))); rmse_w=float(np.sqrt(np.mean((hm[wet]-ha[wet])**2)))
    front_m=float(x[np.where(hm>1e-3)[0].max()]) if (hm>1e-3).any() else 0.0; front_a=u*T
    vol_in=float(np.sum(ha)*dx*3*dx); vol_m=float(np.sum(r.h_final)*dx*dx)
    return dict(dx=dx,u=u,n=n,rmse=rmse,rmse_wet=rmse_w,h0_model=float(hm[0]),h0_exact=float(ha[0]),front_model=front_m,front_exact=front_a,
                mass_err_pct=float(r.mass_error_pct),Fr=float(u/np.sqrt(9.81*ha[0])),rel=rmse_w/float(ha[wet].mean()),x=x.tolist(),hm=hm.tolist(),ha=ha.tolist())
R['wavefront']=[wavefront(dx) for dx in (2.1718,1.0859,0.54295)]
R['wavefront_fast']=wavefront(1.0859,u=0.6,n=0.03)
# GCI on RMSE-free quantity: model depth at x=60 m
# ---- 2. Lake at rest on the surveyed campus, with water against the fence below its crest
c,z0,shift=surveyed_campus(g,canteen='two_step')
eta=float(np.percentile(c.z[c.domain&~c.masks['building']],60))
h0=np.where(c.domain&~c.masks['building'],np.maximum(eta-c.z,0),0.0)
cr={d:np.where(np.isfinite(c.crest[d]),np.maximum(c.crest[d],eta+0.5),np.inf) for d in 'NSEW'}   # all perimeter crests above the lake
ep=g['east_perimeter_cells'](c)
sea_cr=min(float(np.min(c.crest[d][ep&np.isfinite(c.crest[d])])) for d in 'NSEW' if (ep&np.isfinite(c.crest[d])).any())
p=P(dx=c.dx,dy=c.dy,t_end=3600.0)
r=sim(c.z,p,n_map=c.n_map*0.4075,crest=cr,rain_fn=lambda t:0.0,h0=h0,gauge=(30,50),surge_fn=lambda t:sea_cr-0.01,surge_cells=ep)
R['lake']=dict(eta=eta,sea_below_crest_m=0.01,max_dh=float(np.max(np.abs(r.h_final-h0))),max_speed=float(np.max(r.v_max)),surge_in=float(r.volumes.get('surge_in',0)),mass_err_pct=float(r.mass_error_pct),vol=float(h0.sum()*c.dx**2))
# ---- 3. Manning normal depth on a uniform slope
def normal(S=0.002,q=0.05,n=0.03,dx=1.0859,L=330.0):
    nx=int(L/dx); ny=3; x=(np.arange(nx)+0.5)*dx; z=np.tile(-S*x,(ny,1))+10
    cr=wall(z); cr['E'][:,-1]=z[:,-1]                       # free outfall at the downstream end
    inlet=np.zeros(z.shape,bool); inlet[:,0]=True
    p=P(dx=dx,dy=dx,n_manning=n,t_end=5400.0)
    r=sim(z,p,crest=cr,inflow_fn=lambda t:q*ny*dx,inlet_mask=inlet,gauge=(1,nx//2))
    hn=(q*n/np.sqrt(S))**0.6; mid=r.h_final[1,nx//3:2*nx//3]
    return dict(S=S,q=q,n=n,h_normal=float(hn),h_model_mean=float(mid.mean()),err_pct=float(100*(mid.mean()-hn)/hn),Fr=float((q/hn)/np.sqrt(9.81*hn)))
R['normal']=[normal(),normal(S=0.01,q=0.1)]
# ---- 4. Steady weir: basin with constant inflow and one weir face of known length
def weir(Q=0.5,crest_h=0.5,dx=1.0859):
    ny,nx=10,10; z=np.full((ny,nx),5.0); cr=wall(z); cr['E'][:,-1]=5.0+crest_h
    inlet=np.zeros(z.shape,bool); inlet[:,0]=True
    p=P(dx=dx,dy=dx,t_end=7200.0)
    r=sim(z,p,crest=cr,inflow_fn=lambda t:Q,inlet_mask=inlet,gauge=(5,8),h0=np.full((ny,nx),crest_h))
    Lw=ny*dx; H=float(r.h_final[:,-1].mean()-crest_h); Ht=(Q/(1.7*Lw))**(2/3)
    return dict(Q=Q,L=Lw,head_model=H,head_theory=float(Ht),err_pct=float(100*(H-Ht)/Ht))
R['weir']=[weir(0.5),weir(2.0)]
json.dump(R,open(ROOT+'/out/verify.json','w'))
for k,v in R.items():
    vs=v if isinstance(v,list) else [v]
    for x in vs: print(k,{a:(round(b,5) if isinstance(b,float) else b) for a,b in x.items() if not isinstance(b,list)})
