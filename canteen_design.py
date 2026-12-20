import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Design values and diagnostics of the canteen reservoir law (Proposition 6) on the measured canteen section:
# outlet needed to stop the spill, present outlet at the 25-year peak, share of the depth held by the sill,
# effect of halving the contributing area, response time while spilling, per-storm A_c and the spill-rim width.
import json, pickle, sys, numpy as np
sys.path.insert(0, ROOT)
import lib
from canteen_law import peak_depth, V_of, ZS, ZF, GY, GX, z, k as K0, A as CELL, C, series, fit
OUT = ROOT+'/out'
L = json.load(open(f'{OUT}/canteen_law.json')); Ac, a, b = L['Ac'], L['a'], L['b']
ridf = lib.load_engine()['ridf_depth_mm']
ip = lambda T: float(ridf(T, 10.0)) / 10 * 60 / 3.6e6            # peak 10-min intensity (m/s)
AF = float(C.sum() * CELL); CM = lib.REFIT['canteen_catch_mult']
D = {}
for T in (2, 5, 10, 25, 50, 100, 200):
    D[str(T)] = dict(i_mm_h=ip(T) * 3.6e6, Q_Ls=ip(T) * Ac * 1000)
d25 = peak_depth(ip(25), Ac, a, b); sill = ZS - z[GY, GX]
D['present_Ls_25'] = K0 * V_of(z[GY, GX] + d25) * 1000
D['sill_share_25'] = sill / d25
D['A_gutter'] = CM * AF; D['A_floor'] = AF
D['half_Ac_25'] = peak_depth(ip(25), Ac, a, b, Acc=Ac / 2)
h25 = d25 - sill
D['tau_spill_s'] = AF / (K0 * AF + a * b * max(h25, 1e-4) ** (b - 1))
# contributing area fitted storm by storm (filling phase only)
R = pickle.load(open(f'{OUT}/probe_rain.pkl', 'rb'))
D['Ac_by_storm'] = {str(T): fit({T: r})[0] for T, r in R.items()}
# width of the spill rim: faces between strip cells and neighbouring cells no higher than the spill crest
G = pickle.load(open(f'{OUT}/geom_surveyed.pkl', 'rb')); zz = G['z'] - 5; dom = G['domain']
faces = 0
for y, x in zip(*np.where(C)):
    for dy, dx_ in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        yy, xx = y + dy, x + dx_
        if 0 <= yy < zz.shape[0] and 0 <= xx < zz.shape[1] and dom[yy, xx] and not C[yy, xx] and zz[yy, xx] <= ZS + 0.005:
            faces += 1
D['rim_faces'] = faces; D['rim_width_m'] = faces * 1.0858901038387712
D['weir_a_rim'] = 1.705 * D['rim_width_m']
D['sill_depth'] = float(sill); D['d25_law'] = float(d25)
json.dump(D, open(f'{OUT}/canteen_design.json', 'w'), indent=1)
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in D.items() if not k.isdigit()}, indent=0))
