import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np
sys.path.insert(0,ROOT); import fv
dx=0.5; nx=400; ny=3; x=(np.arange(nx)+0.5)*dx-100; z=np.zeros((ny,nx)); h0=np.where(x<0,1.0,0.0)*np.ones((ny,1))
act=np.ones((ny,nx),bool); cr={d:np.full(z.shape,np.inf) for d in 'NSEW'}
T=10.0; r=fv.run(z,np.zeros((ny,nx)),act,cr,dx,T,h0=h0,cfl=0.4)
g=9.81; c0=np.sqrt(g*1.0)
ha=np.where(x<=-c0*T,1.0,np.where(x>=2*c0*T,0.0,(4/(9*g))*(c0-x/(2*T))**2))
hm=r['h_final'][1]; m=(x>-c0*T-5)&(x<2*c0*T+5)
rmse=float(np.sqrt(np.mean((hm[m]-ha[m])**2)))
front=float(x[np.where(hm>1e-3)[0].max()]); print('FV Ritter rmse',rmse,'front',front,'exact',2*c0*T,'mass',r['mass_err_pct'])
# same test with the CA engine
from lib import *
gg=load_engine(); P=gg['Params']
rc=gg['simulate'](z+0.0,P(dx=dx,dy=dx,n_manning=0.001,t_end=T,h_wet=1e-4),crest=cr,rain_fn=lambda t:0.0,h0=h0,gauge=(1,200))
hc=rc.h_final[1]; rm2=float(np.sqrt(np.mean((hc[m]-ha[m])**2))); fr2=float(x[np.where(hc>1e-3)[0].max()])
print('CA Ritter rmse',rm2,'front',fr2)
json.dump(dict(fv_rmse=rmse,fv_front=front,exact_front=2*c0*T,ca_rmse=rm2,ca_front=fr2,fv_mass=r['mass_err_pct'],ca_mass=float(rc.mass_error_pct)),open('out/ritter.json','w'))
