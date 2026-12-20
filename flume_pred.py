import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,json,time,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine()
# rig configuration that passed the blind test: original geometry, frozen parameters (no refit)
c=g['load_lipay_campus'](f'{W}/lipay_landuse_60x100.csv',slope_w=g['RUN']['slope_w']); z0=c.z.copy()
E_=np.isfinite(c.crest['E']); c.crest['E']=np.where(E_,z0+2.08,np.inf)
ep=g['east_perimeter_cells'](c)
for dd in ('N','S','W'):
    f=ep&np.isfinite(c.crest[dd])&~c.masks['gates']; c.crest[dd]=np.where(f,z0+2.08,c.crest[dd])
sea_cr=[]
for d in ('N','S','E','W'):
    cr=c.crest[d]; fin=c.domain&np.isfinite(cr)&ep&~c.masks['gates']; sea_cr+=list(cr[fin])
sea_cr=np.array(sea_cr); ground=float(z0[ep].mean())
area=float(c.domain.sum()*c.dx*c.dy*c.rain_w[c.domain].mean())
VOL=136.6; DUR=40*60.0; i_ms=VOL/DUR/area
rain=lambda t: i_ms if t<DUR else 0.0
P=dict(g['FROZEN_PARAMS'])
LT=9.747; LQ=87970.16; LL=95.0
run=g['make_runner'](c,rain,g['Params']()); gauge=g['pick_gauge'](c)
t_end=12*LT*60+60
out={'config':'original rig geometry, frozen parameters (blind-test configuration), 2.08 m east wall on all sea faces',
     'rain':f'constant block {VOL} m3 prototype over {DUR/60:.0f} min (i = {i_ms*1000*3600:.1f} mm/h), then dry; Datasets 1-3 rain volume',
     'onset_head_m':'sea level above lowest wall crest > 0','lowest_crest_above_ground_m':float(sea_cr.min()-ground),
     'mean_crest_above_ground_m':float(sea_cr.mean()-ground),'cases':[]}
for h in (None,-0.10,0.10,0.25,0.50):
    T0=time.time()
    kw={} if h is None else {'surge_fn':(lambda t,lv=float(sea_cr.mean()+h): lv)}
    r=run(gauge=gauge,t_end=t_end,**kw,**P)
    gs={}
    for k in ('gate1','gate2','gateN'):
        q=np.asarray(r.q_gates[k])
        gs[k]=None if q is None else dict(peak_m3s=float(q.max()),vol_m3=float(np.trapezoid(q,np.asarray(r.t))))
    qt=np.asarray(r.q_out) if hasattr(r,'q_out') else None
    hc=np.asarray(r.h_gauge)
    case=dict(head_above_mean_crest_m=h,sea_inflow_m3=float(r.volumes.get('surge_in',0.0)),volumes={k:float(v) for k,v in r.volumes.items() if isinstance(v,(int,float))},
              total_out_peak_m3s=None if qt is None else float(qt.max()),canteen_peak_m=float(r.h_max[c.masks['canteen']].max()),gauge_peak_m=float(np.max(hc)),peak_depth_m=float(r.h_max[c.domain&~c.masks['building']].max()),gates=gs,secs=round(time.time()-T0))
    out['cases'].append(case); print(case,flush=True)
json.dump(out,open(ROOT+'/out/flume_predictions.json','w'),indent=1); print('DONE')
