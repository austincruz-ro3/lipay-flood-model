import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import numpy as np
from lib import *
def surveyed_campus_k(g,k=1,csv=None,canteen='measured'):
    """surveyed geometry with every cell-count width multiplied by k (k=2 on the 0.54 m grid); canteen as in lib.surveyed_campus"""
    g['CANTEEN_DROP']=8*IN; g['LEDGE_RAISE']=8*IN
    c=g['load_lipay_campus'](csv or f'{W}/lipay_landuse_60x100.csv',slope_w=g['RUN']['slope_w']); z0=c.z.copy()
    from scipy import ndimage as ndi
    m=c.masks['court']; d=ndi.distance_transform_edt(~c.masks['gate2']); c.z[m]+=6.5*IN*d[m]/d[m].max()
    E=np.isfinite(c.crest['E'])
    adds=[13*IN]*k+[5*IN]*k
    for y,x in zip(*np.where(E)):
        for kk,add in enumerate(adds):
            if x-kk>=0 and c.domain[y,x-kk] and not c.masks['building'][y,x-kk]: c.z[y,x-kk]+=add
    c.crest['E']=np.where(E,z0+2.08,np.inf)
    ep=g['east_perimeter_cells'](c)
    for dd in ('N','S','W'):
        f=ep&np.isfinite(c.crest[dd])&~c.masks['gates']; c.crest[dd]=np.where(f,z0+2.08,c.crest[dd])
    shift=float((c.z[ep]-z0[ep]).mean())
    if k>1:   # gate throats: on the fine grid a gate is k cells deep, so every gate cell outward of a throat cell is lowered to the throat
        G_=c.masks['gates']; thr=G_&(c.z<z0[G_].max()-0.2)
        for _ in range(k):
            for gm,(di,dj) in (('gate1',(0,1)),('gate2',(0,1)),('gateN',(1,0))):
                ys,xs=np.where(c.masks[gm]&~thr)
                for y,x in zip(ys,xs):
                    yy,xx=y+di,x+dj
                    if yy<c.z.shape[0] and xx<c.z.shape[1] and thr[yy,xx]:
                        c.z[y,x]=c.z[yy,xx]; thr[y,x]=True
                        for dd in 'NSEW':
                            if np.isfinite(c.crest[dd][y,x]): c.crest[dd][y,x]=c.z[y,x]
    if canteen=='measured': measured_canteen(c,k)
    else: c.canteen_geometry='two_step'
    return c,z0,shift
def fine_engine():
    g=load_engine()
    L=np.loadtxt(f'{W}/lipay_landuse_60x100.csv',delimiter=',',dtype=int)
    np.savetxt(f'{W}/out/lipay_landuse_120x200.csv',np.kron(L,np.ones((2,2),int)),fmt='%d',delimiter=',')
    g['NY'],g['NX']=120,200; g['APRON_CELLS']=2
    return g
def arrival_engine():
    src=open(f'{W}/lipay_v3.py').read().replace("AUTO_RUN = True","AUTO_RUN = False",1)
    a="    ny, nx = z.shape\n    dx, dy = p.dx, p.dy\n"
    assert a in src
    src=src.replace(a,a+"    _ARR.clear(); _ARR.update({k: np.full(z.shape, -1.0) for k in ('t05','t15','t30','t50','t100')})\n",1)
    b="        np.maximum(h_max, h, out=h_max)\n"
    assert b in src
    src=src.replace(b,b+"        for _k,_v in (('t05',0.05),('t15',0.15),('t30',0.30),('t50',0.50),('t100',1.0)):\n            _ARR[_k]=np.where((_ARR[_k]<0)&(h>_v),t,_ARR[_k])\n",1)
    g={"__name__":"lipay_arr","_ARR":{}}
    import io,contextlib,os
    cwd=os.getcwd(); os.chdir(W)
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'lipay_v3.py','exec'),g)
    os.chdir(cwd); return g
def probe_engine():
    """engine that keeps a snapshot of the depth field at every record time (global _SNAP: list of (t, h))"""
    src=open(f'{W}/lipay_v3.py').read().replace("AUTO_RUN = True","AUTO_RUN = False",1)
    a="    ny, nx = z.shape\n    dx, dy = p.dx, p.dy\n"; assert a in src
    src=src.replace(a,a+"    _SNAP.clear()\n",1)
    b="            hg.append([float(h[g]) for g in gauges])\n"; assert b in src
    src=src.replace(b,b+"            _SNAP.append((t, h.astype(np.float32).copy()))\n",1)
    g={"__name__":"lipay_probe","_SNAP":[]}
    import io,contextlib,os
    cwd=os.getcwd(); os.chdir(W)
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'lipay_v3.py','exec'),g)
    os.chdir(cwd); return g
