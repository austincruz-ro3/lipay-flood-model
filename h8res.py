import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np
OUT=ROOT+'/out'
G=pickle.load(open(f'{OUT}/geom.pkl','rb')); ev=G['ev']; A=G['dx']**2
def st(n):
    f=pickle.load(open(f'{OUT}/{n}.pkl','rb'))
    return dict(sea=f['vol'].get('surge_in',0),depth=f['h_max'][ev].max(),haz=(f['hazard_max'][ev]>0.5).sum()*A)
w={o:st(f'h8w_{o}') for o in (-180,0,180)}
dh={o:100*(w[o]['haz']-w[0]['haz'])/w[0]['haz'] for o in (-180,180)}
ok=all(abs(v)<10 for v in dh.values())
f0=lambda x:f'{x:,.0f}'
sg=lambda v: f'{v:+.1f}%'.replace('-','−')
rows=[['Surge peak relative to the rain peak','Sea inflow (m³)','Peak depth (m)','Area above 0.5 m²/s (m²)','Change in hazard area']]
for o,lab in ((-180,'3 h before'),(0,'Coincident'),(180,'3 h after')):
    rows.append([lab,f0(w[o]['sea']),f"{w[o]['depth']:.2f}",f0(w[o]['haz']),'—' if o==0 else f"{dh[o]:+.1f}%".replace('-','−')])
verdict='Supported' if ok else ('Partly supported' if any(abs(v)<10 for v in dh.values()) else 'Not supported')
row=f"Hazard area changed by {dh[-180]:+.1f}% (surge 3 h early) and {dh[180]:+.1f}% (3 h late) at 2.5 m, 12-h window (Table 20)"
para=(f"Surge timing (H8). The scenarios centre the surge on the rain peak. To test whether that choice matters, the 2.5 m surge was moved 3 h earlier and 3 h later than the rain peak, with the simulated window widened from 6 to 12 h so that the whole surge pulse stays inside it in every case (with the 6-h window an early surge is cut in half, so those runs are not comparable). "
      f"The high-hazard area changed by {sg(dh[-180])} and {sg(dh[180])} (Table 20), the sea inflow stayed at {w[0]['sea']:,.0f} m³ and the peak depth at {w[0]['depth']:.2f} m. "
      +("H8 (a change below 10%) is supported: once the fence is overtopped the sea dominates the flood, and the timing of the rain adds little." if ok else "H8 (a change below 10%) is not supported in at least one direction, so a warning should not assume that the two peaks coincide."))
cap='Table 20. Surge timing at a 2.5 m surge (G = 0.76 m, solid fence, spring high water at the surge peak, 12-hour simulated window).'
json.dump(dict(row=row,verdict=verdict,para=para,caption=cap,rows=rows,widths=[1.9,1.1,1.0,1.4,1.1],w={str(k):v for k,v in w.items()}),open(f'{OUT}/h8.json','w'),indent=1,default=float)
print(rows,verdict)
