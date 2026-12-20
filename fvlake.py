import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,numpy as np
sys.path.insert(0,ROOT); from lib import *; import fv
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step')
eta=float(np.percentile(c.z[c.domain&~c.masks['building']],60))
h0=np.where(c.domain,np.maximum(eta-c.z,0),0.0)
cr={d:np.full(c.z.shape,np.inf) for d in 'NSEW'}
r=fv.run(c.z,c.n_map*0.4,c.domain,cr,c.dx,600.0,h0=h0)
print('FV lake: max|dh|',np.abs(r['h_final']-h0).max(),'max speed',r['v_max'].max(),'mass err',r['mass_err_pct'])
