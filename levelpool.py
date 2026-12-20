import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Section 3.15: does a level-pool twin (one flat water surface, filled with the model's sea-flood volume) predict when the
# ground around each building becomes ankle-deep (0.15 m) and thigh-deep (0.50 m)? It is compared with the cellular automaton's
# times of Figure 16 (out/arrival.json from arrfig.py; 2.5 m surge, solid fence, first survey's canteen strip).
import json,pickle,numpy as np
from scipy import ndimage as ndi
G=pickle.load(open(ROOT+'/out/geom.pkl','rb')); M=G['masks']; dom=G['domain']; z=G['z']; A=G['dx']**2
D=pickle.load(open(ROOT+'/out/arrival.pkl','rb')); t=np.asarray(D['t']); S=np.asarray(D['storage']); qs=np.asarray(D['q_surge'])
t0=float(t[np.argmax(qs>0)]); R=json.load(open(ROOT+'/out/arrival.json'))['rows']
lab,nb=ndi.label(M['building']); cent=ndi.center_of_mass(M['building'],lab,range(1,nb+1))
big=[i for i in range(nb) if (lab==i+1).sum()>=25]; order=sorted(big,key=lambda i:(round(cent[i][1]/20),cent[i][0]))   # as in arrfig.py
zz=np.sort(z[dom&~M['building']])
def level(V):               # flat water level that holds the volume V on the open cells
    lo,hi=zz.min(),zz.max()+5
    for _ in range(80):
        m=(lo+hi)/2; lo,hi=(m,hi) if np.clip(m-zz,0,None).sum()*A<V else (lo,m)
    return (lo+hi)/2
eta=np.array([level(max(s,0.0)) for s in S])
out={}
for key,dep,col in (('t15',0.15,1),('t50',0.50,2)):
    pred=[]; ca=[]
    for k,o in enumerate(order):
        ring=ndi.binary_dilation(lab==o+1,iterations=1)&dom&~M['building']; lev=np.median(z[ring])+dep
        if eta.max()<lev or R[k][col] is None: continue
        pred.append((t[np.argmax(eta>=lev)]-t0)/60); ca.append(R[k][col])
    pred=np.array(pred); ca=np.array(ca)
    out[f'r_{key}']=round(float(np.corrcoef(pred,ca)[0,1]),3); out[f'rmse_{key}']=round(float(np.sqrt(np.mean((pred-ca)**2))),2)
json.dump({k:out[k] for k in ('r_t50','rmse_t50','r_t15')},open(ROOT+'/out/levelpool_test.json','w')); print(out)
