import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Benchmark against LISFLOOD-FP 8.1 (inertial solver of Bates et al., 2010, as implemented by its authors).
# Writes the campus as LISFLOOD-FP input files: DEM, Manning grid, weirs on every perimeter face (sea fence, gates,
# low perimeter walls), road cells that drain to FREE boundaries, a sea strip with an HVAR level, the rain as a
# netCDF field, and virtual gauges on every perimeter face. Usage: python lfsetup.py rain|s2.5
import sys,os,json,numpy as np
sys.path.insert(0,ROOT); from lib import *
case=sys.argv[1]; RUN=f'{ROOT}/lf/{case}'; os.makedirs(RUN,exist_ok=True)
g=load_engine(); c,z0,shift=surveyed_campus(g,canteen='measured' if case=='rain' else 'two_step'); fitted_tide(g); rain_fn,t_end,t_ref=storm(g)
P=params(g)
ny,nx=c.z.shape; dx=float(c.dx); D=c.domain; M=c.masks; ep=g['east_perimeter_cells'](c)
DIRS={'N':(-1,0),'S':(1,0),'E':(0,1),'W':(0,-1)}
# ---- padded grid: one row north and south, one column west, three sea columns east
PN,PS,PW,PE=1,1,1,3
NY,NX=ny+PN+PS,nx+PW+PE
cls=np.full((NY,NX),'',dtype=object)            # campus / sea / road / ''
def P_(y,x): return y+PN,x+PW
for y in range(ny):
    for x in range(nx):
        if D[y,x]: cls[P_(y,x)]='campus'
# sea: east pad columns, outside cells east of the campus in each row, pad rows east of the first sea-facing cell
last=[np.where(D[y])[0].max() for y in range(ny)]
for Y in range(NY):
    for X in range(NX-PE,NX): cls[Y,X]='sea'
for y in range(ny):
    for x in range(last[y]+1,nx): cls[P_(y,x)]='sea'
for row,yy in ((0,0),(NY-1,ny-1)):
    x0=min(x for x in range(nx) if ep[yy,x])
    for X in range(x0+PW,NX): cls[row,X]='sea'
cls[(cls=='')]='road'
for row in (0,NY-1):                              # keep road and sea apart in the pad rows
    for X in range(1,NX):
        if cls[row,X]=='sea' and cls[row,X-1]=='road': cls[row,X-1]='nodata'
SEA=case!='rain'
if not SEA: cls[cls=='sea']='nodata'
# ---- DEM and Manning
z_sea_bed=float(z0[ep].min())-3.0
dem=np.full((NY,NX),-9999.0); n=np.full((NY,NX),0.02)
for Y in range(NY):
    for X in range(NX):
        k=cls[Y,X]
        if k=='campus': dem[Y,X]=c.z[Y-PN,X-PW]; n[Y,X]=c.n_map[Y-PN,X-PW]*P['n_scale']
        elif k=='road': dem[Y,X]=float(np.atleast_1d(c.z_road)[0])
        elif k=='sea': dem[Y,X]=z_sea_bed
def asc(fn,a,fmt='%.6f'):
    with open(f'{RUN}/{fn}','w') as f:
        f.write(f'ncols {NX}\nnrows {NY}\nxllcorner 0\nyllcorner 0\ncellsize {dx!r}\nNODATA_value -9999\n')
        np.savetxt(f,a,fmt=fmt)
asc('campus.dem.asc',dem); asc('campus.n.asc',n)
xc=lambda X:(X+0.5)*dx; yc=lambda Y:(NY-Y-0.5)*dx
# ---- weirs and gauges on every face between a campus cell and a non-campus cell
weirs=[]; gauges=[]
for y in range(ny):
    for x in range(nx):
        if not D[y,x]: continue
        Y,X=P_(y,x)
        for d,(dy,dxx) in DIRS.items():
            k=cls[Y+dy,X+dxx]
            if k=='campus' or k=='nodata': continue
            crest=c.crest[d][y,x]
            if not np.isfinite(crest): crest=1000.0
            gate=bool(M['gates'][y,x]) and np.isfinite(c.crest[d][y,x])
            if k=='sea':
                kind='sea' if (ep[y,x] and not M['gates'][y,x] and crest<1000) else 'closed'
                if kind=='closed': crest=1000.0
            else: kind='gate' if gate else 'wall'
            # every linkage is written from the western or northern cell of the pair (E or S face), and the sign
            # that turns the gauge reading into flow out of the campus is stored with the gauge
            if d in ('E','S'): Xw,Yw,dw,sgn=X,Y,d,1.0
            else: Xw,Yw,dw,sgn=X+dxx,Y+dy,{'W':'E','N':'S'}[d],-1.0
            # LISFLOOD-FP's weir reader puts a 'W' linkage on the face east of the named cell and an 'N' linkage on the
            # face south of it (input.cpp, LoadWeir), so the face east/south of (Xw, Yw) is written as W/N
            weirs.append((xc(Xw),yc(Yw),{'E':'W','S':'N'}[dw],P['cw_weir'],crest,0.5,dx))
            gauges.append(dict(y=y,x=x,d=d,kind=kind,X=xc(Xw),Y=yc(Yw),dw=dw,out_sign=sgn))
with open(f'{RUN}/campus.weir','w') as f:
    f.write(f'{len(weirs)}\n')
    for w in weirs: f.write('%.6f %.6f %s %.4f %.6f %.3f %.6f\n'%w)
with open(f'{RUN}/campus.gauge','w') as f:
    f.write(f'{len(gauges)}\n')
    for q in gauges: f.write('%.6f %.6f %s %.6f\n'%(q['X'],q['Y'],q['dw'],dx))
json.dump(gauges,open(f'{RUN}/gauges.json','w'))
# ---- boundaries: FREE where road cells meet the grid edge, HVAR sea level on the east edge
road_cols=[X for X in range(NX) if cls[0,X]=='road']; road_cols_s=[X for X in range(NX) if cls[NY-1,X]=='road']
bci=[f'W 0 {NY*dx!r} FREE 0.01',
     f'N 0 {(max(road_cols)+1)*dx!r} FREE 0.01',
     f'S 0 {(max(road_cols_s)+1)*dx!r} FREE 0.01']
if SEA: bci.append(f'E 0 {NY*dx!r} HVAR sea')
open(f'{RUN}/campus.bci','w').write('\n'.join(bci)+'\n')
if SEA:
    S=float(case[1:]); fn,info=g['make_sea_level_fn'](c,sea_opts(g,shift,S=S),t_ref,t_end)
    ts=np.arange(0,t_end+30,30.0)
    with open(f'{RUN}/campus.bdy','w') as f:
        f.write('sea level (model datum)\nsea\n%d seconds\n'%len(ts))
        for t in ts: f.write('%.6f %.1f\n'%(fn(t),t))
# ---- rain: the CA field rain_fn(t) * weights (canteen catchment applied), as mm per 60-s interval
rw=c.rain_w.copy(); rw[M['canteen']]*=P['canteen_catch_mult']; rw*=c.rain_w.sum()/rw.sum()
W_=np.zeros((NY,NX)); W_[PN:PN+ny,PW:PW+nx]=rw*D
tt=np.arange(0,t_end+60,60.0); depth=np.zeros((len(tt),NY,NX),dtype='f4')
for k in range(len(tt)-1):
    s=np.arange(tt[k]+0.5,tt[k+1],1.0); acc=float(sum(rain_fn(u) for u in s))     # m over the interval
    depth[k]=(1000.0*acc*W_).astype('f4')
# classic inertial solver: rain enters as point sources (one per wet cell), grouped by rain weight so that each
# group shares one time series; LISFLOOD-FP multiplies a point-source value (m2/s) by the cell width
mid=0.5*(tt[:-1]+tt[1:]); rate=np.array([np.mean([rain_fn(u) for u in np.arange(a+0.5,a+60,1.0)]) for a in tt[:-1]])
tq=np.concatenate([[0.0],mid,[tt[-1]]]); rq=np.concatenate([[rate[0]],rate,[rate[-1]]])
wv=np.round(W_,10); groups={}
for Y in range(NY):
    for X in range(NX):
        if wv[Y,X]>0: groups.setdefault(wv[Y,X],[]).append((Y,X))
names={w:f'r{i}' for i,w in enumerate(sorted(groups))}
with open(f'{RUN}/campus.bci','a') as f:
    for w,cells in groups.items():
        for Y,X in cells: f.write(f'P {xc(X)!r} {yc(Y)!r} QVAR {names[w]}\n')
with open(f'{RUN}/campus.bdy','a' if SEA else 'w') as f:
    if not SEA: f.write('rain point sources\n')
    for w,nm in names.items():
        f.write('%s\n%d seconds\n'%(nm,len(tq)))
        for t_,r_ in zip(tq,rq): f.write('%.10e %.1f\n'%(r_*w*dx,t_))
rain_total=float(np.trapezoid(rq,tq)*W_.sum()*dx*dx)
par=f"""DEMfile campus.dem.asc
manningfile campus.n.asc
resroot res
dirroot out
sim_time {t_end}
initial_tstep 1.0
massint 10
saveint 60
bcifile campus.bci
{'bdyfile campus.bdy'}
weirfile campus.weir
gaugefile campus.gauge
acceleration
cfl 0.4
theta 0.9
depththresh {P['h_wet']}
hazard
voutput
elevoff
"""
open(f'{RUN}/campus.par','w').write(par)
json.dump(dict(NY=NY,NX=NX,PN=PN,PW=PW,dx=dx,t_end=t_end,rain_total=rain_total,n_groups=len(groups),
               n_weirs=len(weirs),kinds={k:sum(q['kind']==k for q in gauges) for k in ('sea','gate','wall','closed')}),open(f'{RUN}/setup.json','w'),indent=1)
print('ok',case,NY,NX,len(weirs),json.load(open(f'{RUN}/setup.json'))['kinds'])
