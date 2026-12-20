import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np
G=pickle.load(open(ROOT+'/out/geom.pkl','rb')); ev=G['ev']; A=G['dx']**2
f=pickle.load(open(ROOT+'/out/cmp_s2.5_fvfine.pkl','rb')); c=pickle.load(open(ROOT+'/out/cmp_s2.5_fv.pkl','rb')); ca=pickle.load(open(ROOT+'/out/cmp_s2.5_ca.pkl','rb'))
evf=np.kron(ev,np.ones((2,2),bool)); Af=A/4
fine_haz=float((f['haz_fine'][evf]>0.5).sum()*Af); fine_mean=float(f['h_max_fine'][evf].mean())
coarse_haz=float((c['hazard_max'][ev]>0.5).sum()*A); ca_haz=float((ca['hazard_max'][ev]>0.5).sum()*A)
r=dict(coarse_sea=float(c['V_sea']),fine_sea=float(f['V_sea']),sea_pct=100*(f['V_sea']-c['V_sea'])/c['V_sea'],coarse_mean=float(c['h_max'][ev].mean()),fine_mean=fine_mean,
       coarse_haz=coarse_haz,fine_haz=fine_haz,ca_haz=ca_haz,fine_peak=float(f['h_max_fine'][evf].max()),mass=float(f['mass_err_pct']))
gap_c=ca_haz/coarse_haz; gap_f=ca_haz/fine_haz
if abs(fine_haz-coarse_haz)/coarse_haz<0.15:
    r['verdict']=(f"The full solver changes little with its grid (sea inflow {r['sea_pct']:+.1f}%, mean depth {100*(fine_mean-r['coarse_mean'])/r['coarse_mean']:+.1f}%, "
                  f"high-hazard area {100*(fine_haz-coarse_haz)/coarse_haz:+.0f}%), so most of the gap, a factor of {gap_f:.1f} on the finer grid, comes from the equations: "
                  "the local-inertial cellular automaton, which leaves out advection, gives the larger hazard area.")
else:
    r['verdict']=f"The full solver's hazard area moved by {100*(fine_haz-coarse_haz)/coarse_haz:+.0f}% with the finer grid, so part of the gap comes from resolution; on the finer grid the cellular automaton's area is {gap_f:.1f} times the solver's."
json.dump(r,open(ROOT+'/out/fine.json','w'),indent=1); print(r)
