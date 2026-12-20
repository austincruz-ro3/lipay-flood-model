import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,time,pickle,numpy as np
sys.path.insert(0,ROOT); from lib import *
OUT=ROOT+'/out'; os.makedirs(OUT,exist_ok=True)
which=sys.argv[1]
# sea runs (A, B) use the survey's first canteen geometry; rain-only runs (R) use the measured canteen section
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='two_step'); T,_,_=fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
run=g['make_runner'](c,rain_fn,g['Params']()); gauge=g['pick_gauge'](c)
def pack(r): return {k:getattr(r,k) for k in ('h_max','v_max','hazard_max')}|{'vol':r.volumes,'t':np.asarray(r.t),'lvl':np.asarray(getattr(r,'surge_level',[]))}
def save(name,obj): pickle.dump(obj,open(f'{OUT}/{name}.pkl','wb')); print(name,'saved',round(time.time()-T0),'s',flush=True)
T0=time.time()
if which=='A':
    P=params(g); base=run(gauge=gauge,t_end=t_end,**P); save('rain_only_two_step',pack(base))
    scen=g['build_scenarios'](c,base,None); ev=g['evaluation_mask'](c,scen)
    pickle.dump({'ev':ev,'z':c.z,'z0':z0,'domain':c.domain,'masks':c.masks,'dx':c.dx,'crest':c.crest,'shift':shift,
                 'foot':{k:(v['levee'],v['basin'],v['pump']) for k,v in scen.items() if not k.startswith('_')}},open(f'{OUT}/geom.pkl','wb'))
    fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift),t_ref,t_end)
    r=g['run_scenarios'](c,run,{'Eastern Seawall':scen['Eastern Seawall']},gauge=gauge,t_end=t_end,surge_fn=fn,**P)
    save('s25_wall',pack(r['Eastern Seawall']))
    for off in (-180.0,):
        fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,offset_min=off),t_ref,t_end)
        save(f's25_off{int(off)}',pack(run(gauge=gauge,t_end=t_end,surge_fn=fn,**P)))
if which=='B':
    for name,kw,off in (('s25_fence',{},0.0),('s25_cw1.3',{'cw_weir':1.3},0.0),('s25_cw1.9',{'cw_weir':1.9},0.0),('s25_off180',{},180.0)):
        fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,offset_min=off),t_ref,t_end)
        save(name,pack(run(gauge=gauge,t_end=t_end,surge_fn=fn,**params(g,**kw))))
if which=='R':   # rain only on the measured canteen section: Table 12 and the rain panels of Figures 6 and 7
    import json
    gm=load_engine(); cm,z0m,shm=surveyed_campus(gm); fitted_tide(gm); rfm,tem,trm=storm(gm)
    runm=gm['make_runner'](cm,rfm,gm['Params']()); gm_=gm['pick_gauge'](cm); Pm=params(gm)
    base=runm(gauge=gm_,t_end=tem,**Pm); save('rain_only',pack(base))
    scen=gm['build_scenarios'](cm,base,None); ev=gm['evaluation_mask'](cm,scen); A=cm.dx**2
    pickle.dump({'ev':ev,'z':cm.z,'z0':z0m,'domain':cm.domain,'masks':cm.masks,'dx':cm.dx,'crest':cm.crest,'shift':shm,
                 'foot':{k:(v['levee'],v['basin'],v['pump']) for k,v in scen.items() if not k.startswith('_')}},open(f'{OUT}/geom_m.pkl','wb'))
    rs=gm['run_scenarios'](cm,runm,{k:v for k,v in scen.items() if not k.startswith('_')},gauge=gm_,t_end=tem,done={'Baseline':base},**Pm)
    T12={}
    for k,r in rs.items():
        bas=scen[k]['basin']
        T12[k]=dict(depth=float(r.h_max[ev].max()),inund=float((r.h_max[ev]>0.01).sum()*A),peakhaz=float(r.hazard_max[ev].max()),
                    speed=float(r.v_max[ev].max()),out=float(r.volumes['out']),stored=float(r.volumes['stored']),pumped=float(r.volumes.get('pumped',0.0)),
                    basin_depth=float(r.h_max[bas].max()) if bas.any() else None,canteen=float(r.h_max[9,35]))
    json.dump(T12,open(f'{OUT}/rain_scen.json','w'),indent=1); print(T12,flush=True)
print('DONE',which,flush=True)
