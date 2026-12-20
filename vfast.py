import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); P=g['Params']; sim=g['simulate']
R=json.load(open('out/verify.json'))
def wf(dx,u,n,T=600.0,L=420.0):
    nx=int(round(L/dx)); z=np.zeros((3,nx)); p=P(dx=dx,dy=dx,n_manning=n,t_end=T,h_wet=1e-4)
    inlet=np.zeros(z.shape,bool); inlet[:,0]=True
    q=lambda t:u*((7/3)*n**2*u**3*max(t,1e-9))**(3/7)*3*dx
    r=sim(z,p,crest={d:np.full(z.shape,np.inf) for d in 'NSEW'},inflow_fn=q,inlet_mask=inlet,gauge=(1,0))
    x=(np.arange(nx)+0.5)*dx; hm=r.h_final[1]; ha=np.clip((7/3)*n**2*u**2*(u*T-x),0,None)**(3/7); wet=ha>0
    rm=float(np.sqrt(np.mean((hm[wet]-ha[wet])**2)))
    return dict(dx=dx,u=u,n=n,h0_model=float(hm[0]),h0_exact=float(ha[0]),rmse_wet=rm,rel=rm/float(ha[wet].mean()),front_model=float(x[np.where(hm>1e-3)[0].max()]),front_exact=u*T,Fr=float(u/np.sqrt(9.81*ha[0])),
                h60=float(np.interp(60,x,hm)),x=x.tolist(),hm=hm.tolist(),ha=ha.tolist(),mass_err_pct=float(r.mass_error_pct))
R['wavefront_fast']=wf(1.0859,0.6,0.03)
R['wavefront_lown']=wf(1.0859,0.5,0.01)
for k in ('wavefront_fast','wavefront_lown'):
    w=R[k]; print(k,{a:round(b,4) for a,b in w.items() if not isinstance(b,list)})
# grid convergence of h at x = 60 m (u=0.2)
hs=[]
for w in R['wavefront']:
    x=np.array(w['x']); hs.append(float(np.interp(60,x,np.array(w['hm']))))
f3,f2,f1=hs  # coarse, medium, fine
e32=f3-f2; e21=f2-f1; r=2.0
p_=np.log(abs(e32/e21))/np.log(r) if e21!=0 else float('nan')
gci=1.25*abs(e21/f1)/(r**p_-1)
ha60=float(((7/3)*0.03**2*0.2**2*(120-60))**(3/7))
R['gci']=dict(h60=[f3,f2,f1],p=float(p_),gci_fine_pct=float(100*gci),exact=ha60)
print(R['gci'])
json.dump(R,open('out/verify.json','w'))
