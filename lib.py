import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import os,io,contextlib,numpy as np,pandas as pd
from scipy import ndimage as ndi
W=ROOT
IN=0.0254
REFIT=dict(zip(['canteen_drain_k_per_h','canteen_catch_mult','n_scale','horton_scale'],[3.5479,4.4442,0.4075,0.1964]))
def load_engine():
    src=open(f'{W}/lipay_v3.py').read().replace("AUTO_RUN = True","AUTO_RUN = False",1)
    g={"__name__":"lipay_eng"}; cwd=os.getcwd(); os.chdir(W)
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'lipay_v3.py','exec'),g)
    os.chdir(cwd); return g
def measured_canteen(c,k=1):
    """Measured canteen cross-section (team survey, December 2026) on a grid refined k times: the strip floor lies 8 in below
    the ledge lip of its column; the canteen's normal floor, 7.8 in above the strip floor, is open along the west half of the
    canteen block (rows 1-8, columns 36-44 of the 60 x 100 grid; the east half is a room wall), and the passage at the strip's
    west end (column 35) is raised to the same floor level."""
    z=c.z; C=c.masks['canteen']; L=c.masks['ledge']; ny,nx=z.shape
    for y,x in zip(*np.where(C)):
        yy=y+1
        while yy<ny and C[yy,x]: yy+=1
        if yy<ny and L[yy,x]: z[y,x]=z[yy,x]-8*IN
    fl={x:z[9*k,x]+7.8*IN for x in range(35*k,53*k)}
    for x in range(36*k,45*k):
        for y in range(1*k,9*k):
            if c.masks['building'][y,x]:
                c.masks['building'][y,x]=False; c.masks['concrete'][y,x]=True; z[y,x]=fl[x]
    for x in range(35*k,36*k):
        for y in range(1*k,9*k):
            if c.masks['apron'][y,x]: z[y,x]=max(z[y,x],fl[x])
    c.canteen_geometry='measured'
    return c
def surveyed_campus(g,canteen='measured'):
    """surveyed campus; canteen='measured' (default) applies the measured canteen cross-section, 'two_step' keeps the
    survey's first canteen geometry (strip 8 in below the court and ledge 8 in above it), used by the sea-side runs"""
    g['CANTEEN_DROP']=8*IN; g['LEDGE_RAISE']=8*IN
    orig=g['load_lipay_campus']; OFF=[0.0]
    c=orig(f'{W}/lipay_landuse_60x100.csv',slope_w=g['RUN']['slope_w']); z0=c.z.copy()
    m=c.masks['court']; d=ndi.distance_transform_edt(~c.masks['gate2']); c.z[m]+=6.5*IN*d[m]/d[m].max()
    E=np.isfinite(c.crest['E'])
    for y,x in zip(*np.where(E)):
        for kk,add in enumerate((13*IN,5*IN)):
            if x-kk>=0 and c.domain[y,x-kk] and not c.masks['building'][y,x-kk]: c.z[y,x-kk]+=add
    c.crest['E']=np.where(E,z0+2.08,np.inf)
    ep=g['east_perimeter_cells'](c)
    for dd in ('N','S','W'):
        f=ep&np.isfinite(c.crest[dd])&~c.masks['gates']; c.crest[dd]=np.where(f,z0+2.08,c.crest[dd])
    shift=float((c.z[ep]-z0[ep]).mean())
    if canteen=='measured': measured_canteen(c,1)
    else: c.canteen_geometry='two_step'
    return c,z0,shift
def fitted_tide(g):
    df=pd.read_csv(f'{W}/subic.csv',skiprows=[1]); t=pd.to_datetime(df['time'].str.replace('Z',''))
    T=g['fit_tide'](t,df['sea_level'].to_numpy(float)/1000.0)
    g['TIDE_DEMO']={'epoch':T['epoch'],'mean_m':0.0,'const':T['const']}
    return T,t,df['sea_level'].to_numpy(float)/1000.0
def storm(g):
    rc=g['RUN']['rain']; full,win=g['design_storm'](rc)
    return g['hyetograph_rain_fn'](win), win.duration_s+rc['tail_s'], win.peak_time_s
def sea_opts(g,shift,G=0.76,S=2.5,offset_min=0.0):
    return {**g['SURGE']['sea'],'ground_above_msl_m':G+shift,'surge_peak_m':S,'tide':'demo','msl_baseline':'mean',
            'tide_start':'2026-08-16 00:00','surge_peak_offset_min':offset_min}
def params(g,**kw):
    g['FROZEN_PARAMS'].update(REFIT); p=dict(g['FROZEN_PARAMS']); p.update(kw); return p
