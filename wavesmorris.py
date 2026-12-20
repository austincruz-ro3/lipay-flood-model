import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys; sys.path.insert(0,ROOT); import figs
g=9.81; G0=0.76; c0=2.08; T0=0.81
def q_wave(Rc,H):   # EurOtop (2018) vertical wall, non-impulsive, mean value; Rc>0
    return 0.047*np.sqrt(g*H**3)*np.exp(-(2.35*np.maximum(Rc,0)/H)**1.3)
S=np.linspace(0.5,2.03,400); Rc=G0+c0-(T0+S); d=T0+S-G0
cases={'H = 0.3 m':0.3*np.ones_like(S),'H = 0.6 m':0.6*np.ones_like(S),'depth-limited H = 0.5 d':0.5*d}
W={}
for k,H in cases.items():
    q=q_wave(Rc,H)*1000  # L/s per m
    W[k]={str(lim):(float(S[np.argmax(q>=lim)]) if (q>=lim).any() else None) for lim in (0.1,1.0,10.0)}
    W[k]['q_at_2.0']=float(q[np.argmin(abs(S-2.0))])
# Morris screening of the sea inflow (Proposition 5) and of the head over the fence
L=72.75; at=0.32e-8; asu=2.12e-8
names=['Ground error δG','Fence height c','Campus/Subic tide ratio','Weir coefficient C_w','Surge height S','Surge duration factor']
lo=np.array([-0.13,2.05,0.43,1.44,2.0,0.75]); hi=np.array([0.13,2.11,1.0,1.86,3.0,1.25])
def model(x):
    dG,c,ra,cw,s,tm=x
    G=0.879-0.119*ra+dG; eta=ra*T0+s; h=max(eta-(G+c),0.0)
    a=at*ra+asu*s/tm**2
    return (3*np.pi/8)*cw*L*h**2/np.sqrt(a), h
rng=np.random.default_rng(3); k=6; r=200; p=4; delta=p/(2*(p-1))
EE=[[[],[]] for _ in range(k)]
for _ in range(r):
    x=rng.integers(0,p-delta*(p-1)+1e-9,size=k)/(p-1) if False else rng.choice(np.arange(p)/(p-1),size=k)
    x=np.where(x+delta>1,x-delta,x)
    f=model(lo+x*(hi-lo))
    for j in rng.permutation(k):
        x2=x.copy(); x2[j]+=delta; f2=model(lo+x2*(hi-lo))
        for o in (0,1): EE[j][o].append((f2[o]-f[o])/delta)
        x,f=x2,f2
M={n:dict(mu_star_V=float(np.mean(np.abs(EE[j][0]))),sigma_V=float(np.std(EE[j][0])),mu_star_h=float(np.mean(np.abs(EE[j][1]))),sigma_h=float(np.std(EE[j][1]))) for j,n in enumerate(names)}
json.dump(dict(waves=W,morris=M),open(ROOT+'/out/waves_morris.json','w'),indent=1)
fig,ax=plt.subplots(1,2,figsize=(6.6,2.8))
a=ax[0]
for (k_,H),col in zip(cases.items(),('#1d4ed8','#7c3aed','#c2410c')):
    a.semilogy(S,np.maximum(q_wave(Rc,H)*1000,1e-4),color=col,lw=1.5,label=k_)
for lim in (0.1,1.0): a.axhline(lim,color='#6b7280',ls=':',lw=0.8)
a.axvline(2.03,color='k',lw=0.8); a.text(2.0,3e-4,'still-water\nthreshold 2.03 m',ha='right',fontsize=6.5)
a.set_ylim(1e-4,100); a.set_xlabel('Surge at spring high water (m)'); a.set_ylabel('Wave overtopping (L/s per m)'); a.set_title('(a) Waves over the fence before it is overtopped',loc='left',fontsize=8)
a.legend(frameon=False,fontsize=6.5,loc='upper left')
a=ax[1]; order=sorted(names,key=lambda n:M[n]['mu_star_V'])
mx=max(M[n]['mu_star_V'] for n in names)
a.barh(range(k),[M[n]['mu_star_V']/mx for n in order],color='#1d4ed8',height=0.5,label='μ* (importance)')
a.barh(np.arange(k)-0.0,[M[n]['sigma_V']/mx for n in order],color='none',edgecolor='#c2410c',height=0.5,lw=1.2,label='σ (interaction)')
a.set_yticks(range(k)); a.set_yticklabels(order,fontsize=7); a.set_xlabel('Elementary effect on sea inflow (scaled)'); a.set_title('(b) Morris screening of the sea inflow',loc='left',fontsize=8); a.legend(frameon=False,fontsize=6.5,loc='lower right')
fig.tight_layout(); fig.savefig(ROOT+'/fig/F_waves_morris.png')
print(json.dumps(W,indent=0)); [print(n,{a:round(b,3) for a,b in v.items()}) for n,v in M.items()]
