import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figure: sea inflow under sea-level rise (volume law + simulations) and the return-period response of the rain-only flood
import json,os,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT=ROOT+'/out'
L=json.load(open(f'{OUT}/slrlaw.json')); S=np.array(L['S']); SL=json.load(open(f'{OUT}/slr.json'))
RP=json.load(open(f'{OUT}/rp.json')) if os.path.exists(f'{OUT}/rp.json') else {}
plt.rcParams.update({'font.size':7.5,'axes.titlesize':8,'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False})
COL={0.0:'#9ecae1',0.2:'#3182bd',0.5:'#08306b'}; INK='#374151'
fig=plt.figure(figsize=(6.8,5.4),layout='constrained'); gs=fig.add_gridspec(2,2,height_ratios=[1.15,1])
ax=fig.add_subplot(gs[0,:])
sim={0.0:{0:[(2.5,137919),(3.0,487863)],1:[(2.5,3125),(3.0,185755)]}}
for k,v in SL.items():
    dz,s=map(float,k.split('_')); sim.setdefault(dz,{0:[],1:[]})
    sim[dz][0].append((s,v['Baseline']['sea'])); sim[dz][1].append((s,v['Eastern Seawall']['sea']))
for dz in (0.0,0.2,0.5):
    lab={0.0:'present sea level',0.2:'+0.2 m sea-level rise',0.5:'+0.5 m sea-level rise'}[dz]
    for wall,ls in ((0,'-'),(1,'--')):
        V=np.array([L['V'][f'{dz}_{s}_{wall}'] for s in S])/1e3
        ax.plot(S,V,ls=ls,color=COL[dz],lw=2.0 if wall==0 else 1.5,label=f'{lab}' if wall==0 else None)
        pts=[p for p in sim[dz][wall] if p[0]<=2.6]
        if pts: ax.plot([p[0] for p in pts],[p[1]/1e3 for p in pts],'o' if wall==0 else 's',ms=4.8,mfc=COL[dz],mec='white',mew=0.8,ls='none',zorder=5)
    for wall,c0 in ((0,2.03),(1,2.43)):
        ax.annotate('',xy=(c0-dz,-12),xytext=(c0-dz,-45),arrowprops=dict(arrowstyle='-|>',color=COL[dz],lw=1.0),annotation_clip=False)
ax.set_xlim(1.4,2.62); ax.set_ylim(-5,620); ax.set_xlabel('Surge height at the coast, S (m)'); ax.set_ylabel('Sea water entering the campus (thousand m³)')
ax.plot([],[],color=INK,lw=2.0,label='solid fence (lines: volume law; dots: simulations)'); ax.plot([],[],color=INK,lw=1.5,ls='--',label='fence raised 0.40 m (squares: simulations)')
ax.legend(loc='upper left',frameon=False,fontsize=7); ax.grid(axis='y',color='#e5e7eb',lw=0.6)
ax.set_title('(a) Sea-level rise lowers the overtopping threshold one-for-one (arrows: S* for each case)')
if RP:
    T=[2,5,10,25,50,100]
    for j,(key,lab,sc) in enumerate((('depth','Peak depth on the campus (m)',1),('inund','Flooded area, depth > 1 cm (m²)',1))):
        a=fig.add_subplot(gs[1,j])
        for win,ls,mk,col in (('6h','-','o','#1f5fae'),('24h','--','s','#c2410c')):
            y=[RP[f'{t}_{win}'][key]*sc for t in T]
            a.plot(T,y,ls=ls,marker=mk,color=col,ms=4,lw=1.6,label={'6h':'peak 6 h of the storm','24h':'full 24-h storm'}[win])
        a.set_xscale('log'); a.minorticks_off(); a.set_ylim(0,0.40 if key=='depth' else 2600); a.set_xticks(T); a.set_xticklabels([str(t) for t in T]); a.set_xlabel('Return period (years)'); a.set_ylabel(lab)
        a.grid(color='#e5e7eb',lw=0.6); a.set_title(f'({"bc"[j]}) Rain only: {"peak depth" if key=="depth" else "flooded area"}')
        if j==0: a.legend(frameon=False,fontsize=7,loc='lower right')
fig.savefig(ROOT+'/fig/F_slr_rp.png',dpi=300); print('ok')
