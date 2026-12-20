import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Section 3.3: the fit of the frozen calibration to the flume record rig_bench_v2.csv.
#   Table 8  measures of fit of the five series (prototype scale) and the decomposition of Gupta et al. (2009)
#   Table 9  percentile bootstrap (20,000 resamples of the ten points) and leave-one-out jackknife of each NSE
#   Table 10 one-at-a-time perturbation of the calibrated parameters
#   Table 11 Courant safety factor alpha: flume rows (0.4, 0.2, 0.1) and campus rows ('11c': the pre-survey campus, 25-year rain, 0.4 and 0.2)
#   'refit'  repeats the calibration itself (as lipay_v3.py does with "recalibrate": True) and compares it with FROZEN_PARAMS
# usage: python3 calib_stats.py [8|9|10|11|11c|refit|all]      writes out/calib_stats.json
import sys,json,time,numpy as np
sys.path.insert(0,ROOT); from lib import *
g=load_engine(); RUN=g['RUN']; P=dict(g['FROZEN_PARAMS'])
c=g['load_lipay_campus'](f'{W}/lipay_landuse_60x100.csv',slope_w=RUN['slope_w'])
bench=g['assign_gauges'](c,g['load_bench_csv'](f'{W}/'+RUN['bench_csv'],RUN['bench_q_unit_factor']))
runner=g['make_runner'](c,g['hyetograph_from_inflow'](bench,c=c),g['Params']())
NAMES={'depth_canteen':'Canteen depth','q_gate1':'Gate 1','q_gate2':'Gate 2','q_gateN':'Gate N','q_total':'Total outflow'}
def run(**ov):
    return runner(t_end=RUN['t_end_diag'],gauge=g['gauge_list'](bench),**{**P,**ov})
def pairs(res):
    out={}
    for n,(t,y) in g['scored_series'](bench).items():
        s=g['sim_series'](res,n,bench); out[n]=(np.asarray(t,float),np.asarray(y,float),np.interp(t,res.t,s),np.asarray(res.t),np.asarray(s))
    return out
def nse(o,s): return float(1-np.sum((o-s)**2)/np.sum((o-o.mean())**2))
which=sys.argv[1] if len(sys.argv)>1 else 'all'
J=json.load(open(f'{W}/out/calib_stats.json')) if _os.path.exists(f'{W}/out/calib_stats.json') else {}
t0=time.time(); res0=run(); base=pairs(res0)
if which in ('8','all'):
    T8={}
    for n,(t,y,sv,ts,s) in base.items():
        r=float(np.corrcoef(y,sv)[0,1]); a=float(sv.std()/y.std()); bn=float((sv.mean()-y.mean())/y.std())
        # peak error read at the rig sample times; time-to-peak lag from the fine model series and the parabola-refined observed peak,
        # as in the engine's hydrograph_diagnostics()
        T8[n]=dict(nse=nse(y,sv),rmse=float(np.sqrt(np.mean((y-sv)**2))),rmse_pct_peak=float(100*np.sqrt(np.mean((y-sv)**2))/y.max()),
                   e_qp=float(100*(sv.max()-y.max())/y.max()),dtp_min=float((ts[int(np.argmax(s))]-g['_peak_time'](t,y))/60),
                   e_v=float(100*(np.trapezoid(sv,t)-np.trapezoid(y,t))/np.trapezoid(y,t)),r=r,alpha=a,beta_n=bn,
                   gupta=float(1-((a-r)**2+(1-r**2)+bn**2)))
    D=g['hydrograph_diagnostics'](res0,bench); J['table8']=T8; J['engine_diagnostics']=D.to_dict('records') if hasattr(D,'to_dict') else str(D)
    for n,v in T8.items(): print(NAMES[n],{k:round(x,4) for k,x in v.items()})
if which in ('9','all'):
    rng=np.random.default_rng(2026); T9={}
    for n,(t,y,sv,ts,s) in base.items():
        k=len(y); idx=rng.integers(0,k,size=(20000,k)); oo=y[idx]; ss=sv[idx]
        den=((oo-oo.mean(1,keepdims=True))**2).sum(1); b=1-((oo-ss)**2).sum(1)/np.where(den>0,den,np.nan); b=b[np.isfinite(b)]
        jk=np.array([nse(np.delete(y,i),np.delete(sv,i)) for i in range(k)])
        T9[n]=dict(nse=nse(y,sv),boot_lo=float(np.percentile(b,2.5)),boot_hi=float(np.percentile(b,97.5)),share_below_085=float(100*(b<0.85).mean()),
                   jk_min=float(jk.min()),jk_max=float(jk.max()),jk_se=float(np.sqrt((k-1)/k*np.sum((jk-jk.mean())**2))))
        print(NAMES[n],{kk:round(x,3) for kk,x in T9[n].items()})
    J['table9']=T9
if which in ('10','all'):
    cases=[('None (calibrated)',{}),('n_s x 0.7',dict(n_scale=P['n_scale']*0.7)),('n_s x 1.4',dict(n_scale=P['n_scale']*1.4)),
           ('Horton x 0.5',dict(horton_scale=P['horton_scale']*0.5)),('Horton x 2',dict(horton_scale=P['horton_scale']*2)),
           ('f_c x 0.5',dict(horton_fc_scale=0.5)),('f_c x 2',dict(horton_fc_scale=2.0)),('k x 0.5',dict(horton_k_scale=0.5)),('k x 2',dict(horton_k_scale=2.0)),
           ('h_wet 0.5 mm',dict(h_wet=0.0005)),('h_wet 5 mm',dict(h_wet=0.005)),('weir 1.3',dict(cw_weir=1.3)),('weir 1.9',dict(cw_weir=1.9)),
           ('outlet x 0.5',dict(canteen_drain_k_per_h=P['canteen_drain_k_per_h']*0.5)),('outlet x 2',dict(canteen_drain_k_per_h=P['canteen_drain_k_per_h']*2)),
           ('catchment x 0.7',dict(canteen_catch_mult=P['canteen_catch_mult']*0.7)),('catchment x 1.4',dict(canteen_catch_mult=P['canteen_catch_mult']*1.4))]
    T10={}
    for lab,ov in cases:
        pr=base if not ov else pairs(run(**ov)); v={n:nse(y,sv) for n,(t,y,sv,_,_) in pr.items()}; w=min(v,key=v.get)
        T10[lab]=dict(mean=float(np.mean(list(v.values()))),worst=v[w],worst_series=NAMES[w],nse=v); print(lab,round(T10[lab]['mean'],3),round(v[w],3),NAMES[w],flush=True)
    J['table10']=T10
if which in ('11','all'):
    T11={}
    for a in (0.4,0.2,0.1):
        res=run(alpha=a); pr=pairs(res); qt=np.asarray(g['sim_series'](res,'q_total',bench)); tt=np.asarray(res.t)
        v={n:nse(y,sv) for n,(t,y,sv,_,_) in pr.items()}
        T11[str(a)]=dict(peak_total=float(qt.max()),vol_total=float(np.trapezoid(qt,tt)),mean_nse=float(np.mean(list(v.values()))),nse_gateN=v['q_gateN'])
        print('alpha',a,{k:round(x,4) for k,x in T11[str(a)].items()},flush=True)
    J['table11_flume']=T11
if which in ('11c','all'):   # the campus as it was before the survey (load_lipay_campus), frozen parameters, 25-year PAGASA storm
    rf,te,_=storm(g); runc=g['make_runner'](c,rf,g['Params']()); gc=g['pick_gauge'](c); T11c={}
    for a in (0.4,0.2):
        r=runc(gauge=gc,t_end=te,**{**P,'alpha':a})
        if a==0.4: ev=g['evaluation_mask'](c,g['build_scenarios'](c,r,None))
        A=c.dx*c.dy
        T11c[str(a)]=dict(depth=float(r.h_max[ev].max()),inund=float((r.h_max[ev]>0.01).sum()*A),env_volume=float((r.h_max[ev]*A).sum()),
                          speed=float(r.v_max[ev].max()),haz=float(r.hazard_max[ev].max()),peak_out=float(r.q_out.max()),out=float(r.volumes['out']),
                          mass_err_pct=float(r.mass_error_pct))
        print('campus alpha',a,T11c[str(a)],flush=True)
    J['table11_campus']=T11c
if which=='refit':
    g['ENGINE_OPTS'].update(RUN['calibration_start'])
    cal=g['calibrate_manning'](runner,bench,spec={'ladder':[RUN['calibration_free']],'nm_maxfev':RUN['calibration_maxfev']})
    J['refit']=dict(params={k:float(v) for k,v in cal.params.items()},frozen={k:float(v) for k,v in P.items()},mean_nse=float(cal.nse),worst=float(cal.worst),n_runs=int(cal.n_runs))
    print({k:(round(float(cal.params[k]),6),round(P[k],6)) for k in RUN['calibration_free']},'mean NSE',round(cal.nse,4),'worst',round(cal.worst,4))
json.dump(J,open(f'{W}/out/calib_stats.json','w'),indent=1,default=float); print('done in',round(time.time()-t0),'s')
