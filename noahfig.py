import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# NOAH hazard layers around the campus (screenshots of noah.up.edu.ph taken by the team, 19 December 2026; put them in noah/, they are not included)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
P=[('ssa1.jpg','(a) SSA 1: storm tide up to 2 m'),('ssa2.jpg','(b) SSA 2: up to 3 m'),('ssa3.jpg','(c) SSA 3: up to 4 m'),('flood100.png','(d) 100-year rain flood')]
fig,axs=plt.subplots(1,4,figsize=(6.8,3.7))
fig.subplots_adjust(left=0.01,right=0.99,top=0.93,bottom=0.07,wspace=0.06)
for ax,(f,t) in zip(axs,P):
    im=Image.open(f'{ROOT}/noah/{f}').convert('RGB'); w,h=im.size
    ax.imshow(im.crop((int(0.475*w),int(0.165*h),w-int(0.06*w),int(0.93*h)))); ax.set_title(t,fontsize=6.8,loc='left'); ax.axis('off')
fig.text(0.5,0.015,'Blue outline: campus (drawn by the team). Maps rotated so that the sea (east side of the campus plan) is at the bottom. Source: UP NOAH Center hazard maps (noah.up.edu.ph).',ha='center',va='bottom',fontsize=6)
fig.savefig(ROOT+'/fig/F_noah.png',dpi=300)
