import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figure: the rain flood of 6 November 2025 - four photographs (no faces) and the model map with the photo locations
import pickle,numpy as np,json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image,ImageFilter
from scipy import ndimage as ndi
A=ROOT+'/field/photos'; OUT=ROOT+'/out'; FIG=ROOT+'/fig'   # photos: the team's four photographs of 6 November 2025 (not included)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,'axes.titlesize':7.6,'axes.titlelocation':'left','savefig.dpi':300})
def crop(fn,box,blur=None,size=(600,800)):
    im=Image.open(f'{A}/{fn}').convert('RGB')
    if blur:
        for b in blur:
            reg=im.crop(b).filter(ImageFilter.GaussianBlur(18)); im.paste(reg,b[:2])
    return im.crop(box).resize(size)
P=[('2bc04511-image.jpg',(380,300,1880,2000),None,'(1) Canteen strip'),
   ('095015d8-image.jpg',(0,420,1080,1860),None,'(2) Entrance hallway'),
   ('c70f48ab-image.jpg',(300,330,953,1200),[(730,610,880,760)],'(3) Courtyard, from roof'),
   ('92622e0f-image.jpg',(700,250,1900,1850),None,'(4) West gate, outside')]
fig=plt.figure(figsize=(6.6,6.0),layout='constrained')
gs=fig.add_gridspec(2,4,height_ratios=[2.15,3.6])
for k,(fn,box,bl,tt) in enumerate(P):
    ax=fig.add_subplot(gs[0,k]); ax.imshow(crop(fn,box,bl)); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tt,fontsize=6.6)
    for s in ax.spines.values(): s.set_linewidth(0.4)
G=pickle.load(open(f'{OUT}/geom_surveyed.pkl','rb')); M=G['masks']; dom=G['domain']
hm=pickle.load(open(f'{OUT}/cg2_burst45_tail010.pkl','rb'))
M={k:v.copy() for k,v in M.items()}; M['building'][1:9,36:45]=False
ax=fig.add_subplot(gs[1,:])
h=np.where(dom&~M['building'],hm,np.nan); h[h<0.005]=np.nan
im=ax.imshow(h*100,cmap='Blues',vmin=0,vmax=20)
ax.imshow(np.where(M['building'],1,np.nan),cmap='Greys',vmin=0,vmax=2.2)
lab,nb=ndi.label(M['building']); cent=ndi.center_of_mass(M['building'],lab,range(1,nb+1))
big=[i for i in range(nb) if (lab==i+1).sum()>=25]; order=sorted(big,key=lambda i:(round(cent[i][1]/20),cent[i][0]))
for k,o in enumerate(order): cy,cx=cent[o]; ax.text(cx,cy,f'B{k+1}',ha='center',va='center',fontsize=6.2,color='#3e4c59')
ys,xs=np.where(M['gates']); ax.plot(xs,ys,'s',ms=2.4,color='#c2410c')
ax.text(40,4.5,'canteen floor',ha='center',va='center',fontsize=5.8,color='#52606d')
for n,(y,x),(dy,dx) in ((1,(9,36),(-4.5,-6)),(2,(45,10),(-5,4)),(3,(50,8),(5,6)),(4,(46.5,0.3),(7,1.5))):
    ax.plot(x,y,'o',ms=8.5,mfc='white',mec='#b91c1c',mew=1.3,zorder=5); ax.text(x,y,str(n),ha='center',va='center',fontsize=6.4,color='#b91c1c',weight='bold',zorder=6)
ax.text(-1.5,52,'barangay\nroad (ponded)',fontsize=6.0,rotation=90,va='center',ha='right',color='#52606d')
ax.text(101,30,'east fence and sea',fontsize=6.0,rotation=90,va='center',ha='left',color='#52606d')
ax.set_xlim(-6,104); ax.set_xticks([]); ax.set_yticks([])
cb=fig.colorbar(im,ax=ax,shrink=0.75,pad=0.01); cb.set_label('Model peak depth (cm)')
ax.set_title('(5) Model peak depth with the photo locations (plan north up)',fontsize=7.2)
fig.savefig(f'{FIG}/F_field.png'); print('ok')
