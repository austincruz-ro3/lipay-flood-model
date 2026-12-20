import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,pickle,numpy as np,pandas as pd,openpyxl
sys.path.insert(0,ROOT); from lib import *
g=load_engine()
c=g['load_lipay_campus'](f'{W}/lipay_landuse_60x100.csv',slope_w=g['RUN']['slope_w'])
wb=openpyxl.load_workbook(f'{W}/rainonly.xlsx',data_only=True)
def nse(o,s): return 1-np.sum((o-s)**2)/np.sum((o-o.mean())**2)
def kge(o,s):
    r=np.corrcoef(o,s)[0,1]; a=s.std()/o.std(); b=s.mean()/o.mean(); return 1-np.sqrt((r-1)**2+(a-1)**2+(b-1)**2)
P=dict(g['FROZEN_PARAMS']); out={}
for i,k in enumerate(['Dataset1','Dataset2','Dataset3'],1):
    rows=[r for r in list(wb[k].iter_rows(values_only=True))[1:] if r[0] is not None]
    pd.DataFrame({'time_min':[r[0] for r in rows],'q_in_ul_s':[r[2] for r in rows],'depth_canteen_mm':[r[3] for r in rows],'q_gate1_ul_s':[r[4] for r in rows],
                  'q_gate2_ul_s':[r[5] for r in rows],'q_gaten_ul_s':[r[6] for r in rows],'q_total_ul_s':[r[7] for r in rows]}).to_csv(f'{W}/out/rep{i}.csv',index=False)
    bench=g['assign_gauges'](c,g['load_bench_csv'](f'{W}/out/rep{i}.csv'))
    r=g['make_runner'](c,g['hyetograph_from_inflow'](bench,c=c),g['Params']())(t_end=12*9.747*60+60,gauge=g['gauge_list'](bench),**P)
    for n,(t,y) in g['scored_series'](bench).items():
        sim=g['sim_series'](r,n,bench); sv=np.interp(t,r.t,sim)
        out[(i,n)]=(t,y,r.t,sim,nse(y,sv),kge(y,sv)); print(i,n,round(nse(y,sv),3),round(kge(y,sv),3),flush=True)
pickle.dump(out,open(f'{W}/out/rep_blind.pkl','wb')); print('REP DONE')
