import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
ep=g['east_perimeter_cells'](c); sea=[]
for d in 'NSEW':
    cr=c.crest[d]; fin=c.domain&np.isfinite(cr)&ep&~c.masks['gates']; sea+=list(cr[fin])
sea=np.array(sea); dx=c.dx; Cw=1.7
H7=json.load(open('out/h7_predictions.json'))
model={(0.76,2.5,0):137919,(0.76,2.5,1):3125,(0.76,3.0,0):487863,(0.76,3.0,1):185755,(0.63,2.0,0):6970,(0.63,2.5,0):222572,(0.63,2.5,1):24859,(0.89,2.5,0):71939}
out=[]
for p in H7:
    G_,S,wall=p['G'],p['S'],p['wall']
    fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,G=G_,S=S),t_ref,t_end)
    ts=np.arange(0,t_end,5.0); zs=np.array([fn(t) for t in ts]); i=np.argmax(zs)
    a=-(zs[i+12]-2*zs[i]+zs[i-12])/(60.0**2)/2      # curvature from +/-60 s
    crest=sea+(0.4 if wall else 0)
    hp=np.maximum(zs[i]-crest,0)
    Vlaw=(3*np.pi/8)*Cw*dx*np.sum(hp**2)/np.sqrt(a)
    out.append(dict(G=G_,S=S,wall=wall,h_mean=float(hp[hp>0].mean()),a=float(a),V_law=float(Vlaw),V_alg=p['free_weir_m3'],V_model=model[(G_,S,wall)]))
    print(out[-1])
json.dump(out,open('out/law.json','w'),indent=1)
