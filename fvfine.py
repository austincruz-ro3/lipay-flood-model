import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *; import fv
OUT=ROOT+'/out'
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g)
rw=c.rain_w.copy(); rw[c.masks['canteen']]*=P['canteen_catch_mult']; rw*=c.rain_w.sum()/rw.sum()
dk=np.where(c.masks['canteen'],P['canteen_drain_k_per_h']/3600.0,0.0)
ep=g['east_perimeter_cells'](c)
K=lambda a:np.kron(a,np.ones((2,2),dtype=a.dtype))
ny,nx=c.z.shape
cr={}
for d in 'NSEW':
    f=np.full((2*ny,2*nx),np.inf); big=K(c.crest[d])
    sel=np.zeros((2*ny,2*nx),bool)
    if d=='E': sel[:,1::2]=True
    if d=='W': sel[:,0::2]=True
    if d=='N': sel[0::2,:]=True
    if d=='S': sel[1::2,:]=True
    f[sel]=big[sel]; cr[d]=f
dom=K(c.domain); epf=K(ep)
# sea cells at the fine grid: only fine cells that carry a sea-face crest
sea_fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=2.5),t_ref,t_end)
T0=time.time()
r=fv.run(K(c.z),K(c.n_map*P['n_scale']),dom,cr,c.dx/2,t_end,rain_fn=rain_fn,rain_w=K(rw),sea_fn=sea_fn,sea_cells=epf,cw=P['cw_weir'],z_tail=c.z_road,drain_k=K(dk))
# aggregate back to the coarse grid (max of the four sub-cells)
agg=lambda a:a.reshape(ny,2,nx,2).max(axis=(1,3))
out={'h_max':agg(r['h_max']),'v_max':agg(r['v_max']),'hazard_max':agg(r['hazard_max']),'fr_max':agg(r['fr_max']),'h_max_fine':r['h_max'],'haz_fine':r['hazard_max'],
     'V_sea':r['V_sea'],'V_out':r['V_out'],'V_rain':r['V_rain'],'mass_err_pct':r['mass_err_pct'],'secs':time.time()-T0}
pickle.dump(out,open(f'{OUT}/cmp_s2.5_fvfine.pkl','wb')); print('done',out['V_sea'],out['secs'],flush=True)
