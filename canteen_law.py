import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Proposition 7 (canteen reservoir law): the canteen strip is a linear reservoir with a constant contributing area A_c,
# a linear outlet k and a spill onto the canteen floor; at the peak of a 10-min rain block it is in quasi-steady balance:
#     i_p A_c = k V(eta) + a (eta - z_s)^b        ->   peak depth d_p = d_s + h_p,   h_p ~ [(i_p A_c - k A_f d_s)/a]^(1/b)
import pickle,json,numpy as np,sys
sys.path.insert(0,ROOT); import lib
from scipy.optimize import brentq,curve_fit
W=ROOT
G=pickle.load(open(f'{W}/out/geom_surveyed.pkl','rb')); z=G['z']-5; M=G['masks']; C=M['canteen']; A=1.0858901038387712**2
GY,GX=9,35; ZS=float(z[8,35]); ZF=z[C]; AF=C.sum()*A
k=lib.REFIT['canteen_drain_k_per_h']/3600
def V_of(eta): return np.clip(eta-ZF,0,None).sum()*A
def series(r):
    t=r['t']; H=r['H']; i=r['rain']; V=H[:,C].sum(1)*A; lev=H[:,GY,GX]+z[GY,GX]; return t,i,V,lev
def fit(R):
    num=den=0.0; QS=[]; HH=[]
    for T,r in R.items():
        t,i,V,lev=series(r); dV=np.gradient(V,t); pre=(lev<ZS-0.005)&(i>0)&(t>600)
        num+=np.sum((dV+k*V)[pre]*i[pre]); den+=np.sum(i[pre]**2)
    Ac=num/den
    for T,r in R.items():
        t,i,V,lev=series(r); dV=np.gradient(V,t); sp=(lev>ZS+0.01)
        QS.append((i*Ac-k*V-dV)[sp]); HH.append((lev-ZS)[sp])
    QS=np.concatenate(QS); HH=np.concatenate(HH); ok=QS>0
    (a,b),_=curve_fit(lambda h,a,b:a*h**b,HH[ok],QS[ok],p0=(1.8,1.5))
    return Ac,a,b,HH[ok],QS[ok]
def peak_depth(ip,Ac,a,b,kk=None,Acc=None):
    kk=k if kk is None else kk; Acc=Ac if Acc is None else Acc
    f=lambda eta: ip*Acc-kk*V_of(eta)-a*max(eta-ZS,0)**b
    if f(ZS)<=0:   # no spill: linear reservoir steady state
        eta=brentq(lambda e: ip*Acc-kk*V_of(e),ZF.min(),ZS); return eta-z[GY,GX]
    return brentq(f,ZS,ZS+2)-z[GY,GX]
if __name__=='__main__':
    R=pickle.load(open(f'{W}/out/probe_rain.pkl','rb'))
    Ac,a,b,HH,QS=fit(R)
    res=dict(Ac=Ac,a=a,b=b,k_per_h=k*3600,z_spill=ZS,d_sill=float(ZS-z[GY,GX]),A_floor=AF,weir_a_theory=1.705*1.0858901038387712,rows=[])
    print('Ac %.1f m2  spill a %.3f b %.3f (critical weir over one cell: a=%.3f b=1.5)  sill depth %.3f'%(Ac,a,b,1.705*1.0859,ZS-z[GY,GX]))
    for T,r in R.items():
        ip=float(r['rain'].max()); pred=peak_depth(ip,Ac,a,b); ca=float(r['H'][:,GY,GX].max())
        # the pure weir closed form (drain at sill depth, b = 1.5)
        hp=((ip*Ac-k*AF*(ZS-ZF.mean()))/(1.705*1.0859))**(2/3)
        res['rows'].append(dict(T=T,i_mm_h=ip*3.6e6,ca=ca,law=pred,closed=float(ZS-z[GY,GX]+hp)))
        print(T,'i %.0f mm/h  CA %.3f  law %.3f  closed-form %.3f'%(ip*3.6e6,ca,pred,ZS-z[GY,GX]+hp))
    # elasticity of the peak depth to rain intensity
    i2=R[2]['rain'].max(); i100=R[100]['rain'].max()
    res['elasticity']=float(np.log(peak_depth(i100,Ac,a,b)/peak_depth(i2,Ac,a,b))/np.log(i100/i2))
    print('elasticity d ln d / d ln i =',round(res['elasticity'],3))
    json.dump(res,open(f'{W}/out/canteen_law.json','w'),indent=1)
    pickle.dump(dict(HH=HH,QS=QS),open(f'{W}/out/canteen_law_fit.pkl','wb'))
