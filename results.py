import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np
OUT=ROOT+'/out'
G=pickle.load(open(f'{OUT}/geom.pkl','rb')); ev=G['ev']; A=G['dx']**2          # sea runs: survey's first canteen geometry
Gm=pickle.load(open(f'{OUT}/geom_m.pkl','rb')); evm=Gm['ev']                    # rain only: measured canteen section
def L(n): return pickle.load(open(f'{OUT}/{n}.pkl','rb'))
def st(f,ev=ev): return dict(sea=float(f['vol'].get('surge_in',0)),depth=float(f['h_max'][ev].max()),haz=float((f['hazard_max'][ev]>0.5).sum()*A),
                       inund=float((f['h_max'][ev]>0.01).sum()*A),peakhaz=float(f['hazard_max'][ev].max()),speed=float(f['v_max'][ev].max()))
R={}
for n in ('rain_only','s25_fence','s25_wall','s25_cw1.3','s25_cw1.9','s25_off-180','s25_off180'):
    try: R[n]=st(L(n),evm if n=='rain_only' else ev)
    except Exception as e: R[n]=None
R['ev_area']=float(ev.sum()*A)
R['threshold']=json.load(open(f'{OUT}/threshold.json'))
R['h7']=json.load(open(f'{OUT}/h7_predictions.json'))
json.dump(R,open(f'{OUT}/results.json','w'),indent=1)
for k,v in R.items():
    if k not in ('threshold','h7'): print(k,v)
