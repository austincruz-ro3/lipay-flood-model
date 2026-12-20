import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import pickle,json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch,FancyArrow,Rectangle
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9.5,'axes.labelsize':8.5,
                     'legend.fontsize':7.8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':300,'figure.dpi':150})
OUT=ROOT+'/out'; FIG=ROOT+'/fig'
G=pickle.load(open(f'{OUT}/geom.pkl','rb')); M=G['masks']; dom=G['domain']; dx=G['dx']; ev=G['ev']; A=dx*dx   # sea runs: first survey's canteen strip
_GEO={'two_step':G}
try: _GEO['measured']=pickle.load(open(f'{OUT}/geom_m.pkl','rb'))                                              # rain-only runs: measured canteen section
except FileNotFoundError: _GEO['measured']=G
def setgeo(which):
    """switch the module's geometry (masks, domain, evaluation mask) between the two canteen geometries"""
    global G,M,dom,ev
    G=_GEO[which]; M=G['masks']; dom=G['domain']; ev=G['ev']
    return G
ny,nx=dom.shape; W_,H_=nx*dx,ny*dx; ext=[0,W_,H_,0]
INK='#1f2933'; FENCE='#c2410c'; WALL='#7c3aed'
GROUND={'soil':'#e3ead2','concrete':'#e7e3da','court':'#e6d6b3','apron':'#dcd8cf','pad':'#d6d1c4','ledge':'#c9c2b2','canteen':'#bfe3dd','canal':'#8fb8d8'}
DEPTH_B=[0.01,0.15,0.30,0.60,1.20,9]; DEPTH_C=['#d8eef7','#9ccbe6','#4f9bd6','#1f5fae','#0b2e6b']
DEPTH_L=['1–15 cm (ankle)','15–30 cm (below knee)','30–60 cm (knee to thigh)','0.6–1.2 m (to waist)','> 1.2 m (above waist)']
HAZ_B=[0.01,0.1,0.5,1.5,99]; HAZ_C=['#fde68a','#f59e0b','#dc2626','#7f1d1d']
HAZ_L=['Low (h·v < 0.1 m²/s)','Moderate (0.1–0.5): unsafe for children','High (0.5–1.5): unsafe for most people','Extreme (> 1.5 m²/s)']
def img(ax,mask,color,z=1,alpha=1):
    ax.imshow(np.ma.masked_where(~mask,np.ones(mask.shape)),cmap=ListedColormap([color]),extent=ext,interpolation='nearest',zorder=z,alpha=alpha)
def east_faces():
    E=np.isfinite(G['crest']['E'])&dom&~M['gates']; return E
def base(ax,wall=False,labels=True,ground=True):
    ax.set_facecolor('#f1f1ef')
    img(ax,dom,'#f5f2ea',0)
    if ground:
        for k,col in GROUND.items(): img(ax,M[k]&dom,col,0.5)
    return ax
def top(ax,wall=False,labels=True,small=False):
    b=M['building']
    sh=np.zeros_like(b); sh[1:,1:]=b[:-1,:-1]; img(ax,sh&~b&dom,'#9aa0a6',3,0.55)   # soft shadow (south-east)
    img(ax,b,'#59626e',4)
    # fence on every east face
    for y,x in zip(*np.where(east_faces())):
        ax.plot([(x+1)*dx]*2,[y*dx,(y+1)*dx],color=FENCE,lw=2.2 if not small else 1.6,solid_capstyle='butt',zorder=6)
    if wall:
        for y,x in zip(*np.where(east_faces())):
            ax.plot([(x+1)*dx+0.6]*2,[y*dx,(y+1)*dx],color=WALL,lw=1.4,ls=(0,(2,1)),zorder=6)
    fs=6.8 if small else 7.6
    for k,lab,off in (('gate1','Gate 1',(3,4.5)),('gate2','Gate 2',(3,-2.5)),('gateN','Gate N',(2.5,4))):
        r,cc=np.where(M[k]); xm=(cc.mean()+0.5)*dx; ym=(r.mean()+0.5)*dx
        ax.plot(xm,ym,marker='v' if k=='gateN' else '<',color='#b91c1c',ms=6 if not small else 4.5,zorder=8,mec='white',mew=0.6)
        if labels: ax.text(xm+off[0],ym+off[1],lab,fontsize=fs,color='#b91c1c',weight='bold',zorder=9,
                           bbox=dict(fc='white',ec='none',pad=0.8,alpha=0.85))
    if labels:
        r,cc=np.where(M['canteen']); ax.annotate('Canteen strip',((cc.mean()+.5)*dx,(r.mean()+.5)*dx),xytext=((cc.mean()+.5)*dx+6,(r.mean()+.5)*dx+9),
                    fontsize=fs,color=INK,zorder=9,arrowprops=dict(arrowstyle='-',color=INK,lw=0.6),bbox=dict(fc='white',ec='none',pad=0.8,alpha=0.85))
        r,cc=np.where(M['court']); ax.text((cc.mean()+.5)*dx,(r.mean()+.5)*dx,'Covered\ncourt',fontsize=fs,color='#6b5a35',ha='center',va='center',zorder=9)
    ax.set_xlim(-6 if labels else 0,W_+(7 if labels else 2)); ax.set_ylim(H_+ (1 if small else 1),-1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if labels and not small:
        ax.text(-3,H_/2,'BARANGAY ROAD (west)',rotation=90,ha='center',va='center',fontsize=7,color='#6b7280')
        ax.text(W_+4.5,H_/2,'SEA SIDE (east)',rotation=90,ha='center',va='center',fontsize=7,color='#1d4ed8',weight='bold')
def scalebar(ax,x0=4,y0=None,L=20,small=False):
    y0=H_-3 if y0 is None else y0
    ax.add_patch(Rectangle((x0,y0-0.6),L/2,1.2,fc=INK,ec=INK,zorder=10)); ax.add_patch(Rectangle((x0+L/2,y0-0.6),L/2,1.2,fc='white',ec=INK,zorder=10))
    ax.text(x0+L/2,y0-2.0,f'{L} m',ha='center',fontsize=6.5 if small else 7,zorder=10,bbox=dict(fc='white',ec='none',pad=0.5,alpha=0.8))
def north(ax,x,y,s=5):
    ax.annotate('',xy=(x,y-s),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.2),zorder=10)
    ax.text(x,y-s-1.5,'N',ha='center',va='bottom',fontsize=7.5,weight='bold',zorder=10)
    ax.text(x,y+1.2,'plan',ha='center',va='top',fontsize=5.8,color=INK,zorder=10,bbox=dict(fc='white',ec='none',pad=0.4,alpha=0.85))   # plan north of the engineering layout, not true north
def water(ax,f,kind):
    h=f['h_max'] if kind=='depth' else f['hazard_max']; B,C=(DEPTH_B,DEPTH_C) if kind=='depth' else (HAZ_B,HAZ_C)
    m=np.ma.masked_where(~dom|M['building']|(h<B[0]),h)
    ax.imshow(m,cmap=ListedColormap(C),norm=BoundaryNorm(B,len(C)),extent=ext,interpolation='nearest',zorder=2)
def legend_handles(kind,feat=True):
    L,C=(DEPTH_L,DEPTH_C) if kind=='depth' else (HAZ_L,HAZ_C)
    hs=[Patch(fc=c,ec='#9ca3af',lw=0.4,label=l) for c,l in zip(C,L)]
    if feat: hs+=[Patch(fc='#59626e',label='Buildings'),Line2D([],[],color=FENCE,lw=2.2,label='Solid east fence (2.08 m)')]
    return hs
def load(n): return pickle.load(open(f'{OUT}/{n}.pkl','rb'))
def stats(f): 
    return dict(depth=float(f['h_max'][ev].max()),haz=float((f['hazard_max'][ev]>0.5).sum()*A),inund=float((f['h_max'][ev]>0.01).sum()*A),sea=float(f['vol'].get('surge_in',0)))

# ---------- Figure: study domain ----------
def fig_domain():
    setgeo('measured')
    fig,ax=plt.subplots(figsize=(6.5,4.6)); base(ax); top(ax)
    ax.plot([],[]); scalebar(ax); north(ax,W_-3,10)
    hs=[Patch(fc=GROUND['soil'],ec='#9ca3af',lw=.4,label='Open soil'),Patch(fc=GROUND['concrete'],ec='#9ca3af',lw=.4,label='Concrete / paved'),
        Patch(fc=GROUND['court'],ec='#9ca3af',lw=.4,label='Covered court (sloped to Gate 2)'),Patch(fc=GROUND['apron'],ec='#9ca3af',lw=.4,label='Building aprons'),
        Patch(fc=GROUND['canal'],ec='#9ca3af',lw=.4,label='Canals (0.20–0.38 m)'),Patch(fc=GROUND['canteen'],ec='#9ca3af',lw=.4,label='Canteen strip (8 in below its ledge)'),
        Patch(fc='#59626e',label='Buildings'),Line2D([],[],color=FENCE,lw=2.2,label='Solid east fence, 2.08 m'),
        Line2D([],[],marker='<',ls='',color='#b91c1c',label='Outlet gates (open)')]
    fig.legend(handles=hs,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,0.0),columnspacing=1.0,handlelength=1.4,fontsize=7.2)
    fig.subplots_adjust(left=0.01,right=0.99,top=0.99,bottom=0.17)
    fig.savefig(f'{FIG}/F_domain.png'); plt.close(fig)
# ---------- single large depth map ----------
def fig_single(name,kind,title,fn,wall=False):
    setgeo('measured' if name.startswith('rain') else 'two_step')
    f=load(name); s=stats(f)
    fig,ax=plt.subplots(figsize=(6.5,4.6)); base(ax,ground=True); water(ax,f,kind); top(ax,wall=wall); scalebar(ax); north(ax,W_-3,10)
    fig.legend(handles=legend_handles(kind),loc='lower center',ncol=3 if kind=='depth' else 2,frameon=False,bbox_to_anchor=(0.5,0.0),handlelength=1.6)
    fig.subplots_adjust(left=0.01,right=0.99,top=0.99,bottom=0.17 if kind=='depth' else 0.19)
    fig.savefig(fn); plt.close(fig); return s
# ---------- three-panel comparison ----------
def fig_three(kind,fn):
    cases=[('rain_only','(a) Rain only, 25-year storm',False),('s25_fence','(b) 2.5 m surge + rain, solid fence',False),('s25_wall','(c) 2.5 m surge + rain, fence raised 0.40 m',True)]
    fig,axs=plt.subplots(3,1,figsize=(6.5,9.3))
    for ax,(n,t,w) in zip(axs,cases):
        setgeo('measured' if n.startswith('rain') else 'two_step')
        f=load(n); s=stats(f); base(ax); water(ax,f,kind); top(ax,wall=w,small=True); scalebar(ax,small=True); north(ax,W_-2,8,s=4)
        sub=(f"peak depth {s['depth']:.2f} m · flooded area {s['inund']:,.0f} m²" if kind=='depth' else
             f"high-hazard area (h·v > 0.5) {s['haz']:,.0f} m² · peak h·v {f['hazard_max'][ev].max():.2f} m²/s")
        ax.set_title(f'{t}\n{sub}',loc='left',fontsize=8.6,pad=3)
    hs=legend_handles(kind)
    if kind=='depth' or True: hs+= [Line2D([],[],color=WALL,lw=1.4,ls=(0,(2,1)),label='Raised fence (+0.40 m), panel c')]
    fig.legend(handles=hs,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(0.5,0.0),handlelength=1.4,fontsize=7.4)
    fig.subplots_adjust(left=0.0,right=1.0,top=0.965,bottom=0.105,hspace=0.22)
    fig.savefig(fn); plt.close(fig)
if __name__=='__main__':
    fig_domain()
    print(fig_single('rain_only','depth','',f'{FIG}/F_rain_depth.png'))
    fig_three('depth',f'{FIG}/F_maps_depth.png'); fig_three('hazard',f'{FIG}/F_maps_hazard.png')
