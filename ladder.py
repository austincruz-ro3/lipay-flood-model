import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
import sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ARRLV=int(sys.argv[1]) if len(sys.argv)>1 else 0
rows=[('Rain-only outflow and canteen depth',3),('Ground height and fence height',3),('Solver accuracy (exact solutions)',2),('Weir coefficient C_w = 1.70',2),
      ('Overtopping threshold S* ≈ 2.0 m',2),('Thresholds under sea-level rise',2),('Effect of cell size (0.54 m grid)',1),('Same results as LISFLOOD-FP (published code)',1),('Sea flooding rarer than 1 in 1,000 years',2),('Onset of sea flooding at 2–3 m (NOAH maps)',2),('Sea inflow, depth and extent above S*',1),('Rain-only campus flood maps',1),('Time of arrival after overtopping',ARRLV),('Rain flood for 2–100-year storms',0),('High-hazard area above S*',0),('Gate-by-gate flows',0),('Waves over the fence: once in 2 to 100+ years',0),('Rain, sea and waves arrive together (19 years)',2),('Canteen reservoir law (Proposition 6)',1),('Canteen floods first and deepest (campus photos)',3)]
rows=sorted(rows,key=lambda r:-r[1])
cols=['Model only /\nuncertain\n','Verified or\nconsistent between\nmethods','Supported by theory,\nofficial maps or\npublished data','Measured or\nvalidated\n']
colr=['#fca5a5','#fde68a','#93c5fd','#86efac']
fig,ax=plt.subplots(figsize=(6.6,4.7))
for i,(t,lv) in enumerate(rows[::-1]):
    ax.barh(i,lv+1,color=colr[lv],height=0.62); ax.text(-0.05,i,t,ha='right',va='center',fontsize=7.6)
ax.set_xlim(0,4); ax.set_xticks([0.5,1.5,2.5,3.5]); ax.set_xticklabels(cols,fontsize=6.8); ax.set_yticks([])
for s in ('left','top','right'): ax.spines[s].set_visible(False)
ax.set_title('How far each main result has been tested',loc='left',fontsize=9)
fig.subplots_adjust(left=0.40,right=0.99,top=0.92,bottom=0.18); fig.savefig(ROOT+'/fig/F_ladder.png',dpi=300)
