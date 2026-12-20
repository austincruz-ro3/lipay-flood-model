import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys; sys.argv=['x','c']
src=open(ROOT+'/canteen_geom2.py').read().split("grp=sys.argv[1]")[0]
exec(src)
def plain(name,s):
    g=load_engine(); c,z0,shift=surveyed_campus_k(g); fitted_tide(g)
    rain_fn,t_end=series_fn(s,None)
    run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c); r=run(gauge=gauge,t_end=t_end,**params(g))
    hm=np.array(r.h_max); out=dict(name=name,canteen=float(hm[9,35])); print(out,flush=True); return out
res=[plain('era5',R['era5']),plain('ecmwf',R['ecmwf_ifs']),one('burst20','burst',X=20)]
json.dump(res,open(f'{OUT}/canteen_geom2_c.json','w'),indent=1)
