import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Compare LISFLOOD-FP 8.1 with the cellular-automaton twin on the campus cells
import json,glob,pickle,numpy as np,sys; sys.path.insert(0,ROOT); import figs
ev=figs.ev; A=figs.A; OUT=ROOT+'/out'
def rasc(fn):
    with open(fn) as f: hdr=[next(f) for _ in range(6)]
    a=np.loadtxt(fn,skiprows=6); a[a==-9999]=np.nan; return a
res={}
for case in ('rain','s2.5'):
    ev=figs.setgeo('measured' if case=='rain' else 'two_step')['ev']     # rain: measured canteen section; surge: first survey's strip
    R=f'{ROOT}/lf/{case}'; S=json.load(open(f'{R}/setup.json')); PN,PW=1,1; ny,nx=60,100
    crop=lambda a: a[PN:PN+ny,PW:PW+nx]
    hmax=np.nan_to_num(crop(rasc(f'{R}/out/res.max')))
    # h*v maximum from the 60-s snapshots (cell-centred speed from face velocities)
    hz=np.zeros((ny,nx)); vmx=np.zeros((ny,nx))
    for k in range(len(glob.glob(f'{R}/out/res-*.wd'))):
        h=np.nan_to_num(crop(rasc(f'{R}/out/res-{k:04d}.wd')))
        vx=np.nan_to_num(rasc(f'{R}/out/res-{k:04d}.Vx')); vy=np.nan_to_num(rasc(f'{R}/out/res-{k:04d}.Vy'))
        uc=0.5*(vx[:,:-1]+vx[:,1:]); vc=0.5*(vy[:-1,:]+vy[1:,:]); sp=crop(np.sqrt(uc**2+vc**2))
        ok=h>0.02; hz=np.where(ok,np.maximum(hz,h*sp),hz); vmx=np.where(ok,np.maximum(vmx,sp),vmx)
    # sea inflow and outflows from the virtual gauges on every perimeter face
    G=json.load(open(f'{R}/gauges.json')); Q=np.loadtxt(f'{R}/out/res.discharge',skiprows=3)
    t=Q[:,0]; q=Q[:,1:]
    sg=np.array([x['out_sign'] for x in G]); qo=q*sg[None,:]                 # flow out of the campus through each face
    vol=lambda m,s: float(np.trapezoid(np.clip(s*qo[:,m].sum(1),0,None),t))
    sea=np.array([x['kind']=='sea' for x in G]); gate=np.array([x['kind']=='gate' for x in G]); wall=np.array([x['kind']=='wall' for x in G])
    lf=dict(sea=vol(sea,-1) if sea.any() else 0.0,gate_out=vol(gate,1),wall_out=vol(wall,1),
            depth=float(hmax[ev].max()),inund=float((hmax[ev]>0.01).sum()*A),mean=float(hmax[ev].mean()),haz=float((hz[ev]>0.5).sum()*A),peakhaz=float(hz[ev].max()))
    C=pickle.load(open(f'{OUT}/lfca_{case}.pkl','rb')); hc=C['h_max']
    ca=dict(sea=float(C['vol'].get('surge_in',0)),out=float(C['vol']['out']),depth=float(hc[ev].max()),inund=float((hc[ev]>0.01).sum()*A),mean=float(hc[ev].mean()),
            haz=float((C['hazard_max'][ev]>0.5).sum()*A),peakhaz=float(C['hazard_max'][ev].max()))
    a,b=hc[ev],hmax[ev]; csi=lambda x,y: float((x&y).sum()/max((x|y).sum(),1))
    cmp=dict(rmse=float(np.sqrt(np.mean((a-b)**2))),r=float(np.corrcoef(a,b)[0,1]),bias=float(np.mean(b-a)),csi_wet=csi(a>0.01,b>0.01),csi_15=csi(a>0.15,b>0.15),
             csi_haz=csi(C['hazard_max'][ev]>0.5,hz[ev]>0.5) if ((C['hazard_max'][ev]>0.5)|(hz[ev]>0.5)).any() else None)
    res[case]=dict(lf=lf,ca=ca,cmp=cmp)
    pickle.dump(dict(h_max=hmax,hazard_max=hz,v_max=vmx),open(f'{OUT}/lf_{case}.pkl','wb'))
    print(case,json.dumps(res[case],indent=0)[:900])
json.dump(res,open(f'{OUT}/lfcmp.json','w'),indent=1)
