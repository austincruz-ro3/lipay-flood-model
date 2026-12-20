import os as _os
ROOT=_os.path.dirname(_os.path.abspath(__file__)); _os.chdir(ROOT)
# Figure 1 (v12): overview of the study, from measurements to decisions
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'DejaVu Sans'})

INK = '#1f2933'; MUTED = '#52606d'
COLS = [  # header, fill, edge, boxes
    ('1  Measure', '#eef2f7', '#7b8ba1', [
        ('Campus survey', 'ground and canal levels, the\n2.08 m fence, the canteen section'),
        ('1:95 scaled flume', '5 calibration series and\n3 new rain-only runs'),
        ('Public records', 'PAGASA Iba rainfall, Subic tide\ngauge, ERA5 waves, typhoons'),
        ('Flood photographs', '6 November 2025, about 14:50')]),
    ('2  Build and test', '#e8f1fb', '#3b75b5', [
        ('Cellular automaton', 'local-inertial flow on 60 × 100\ncells of 1.09 m; rain and sea'),
        ('Calibrate, then freeze', 'parameters fitted on the flume,\nthen fixed before new runs'),
        ('Blind test', 'three new flume runs predicted\nwith frozen parameters'),
        ('Verify the code', 'exact solutions, mass balance,\na second solver, LISFLOOD-FP')]),
    ('3  Run the campus', '#eaf6ef', '#2f855a', [
        ('Rain', 'design storms of 2 to 200\nyears; canteen reservoir law'),
        ('Sea', 'threshold S* = G + c − T;\nsurges of 1–3 m, sea-level rise'),
        ('Rain, sea and waves', '19 years of records;\nwave run-up at the fence'),
        ('Field comparison', 'the model against the\n6 November 2025 photographs')]),
    ('4  Use the results', '#fdf3e7', '#c27c2c', [
        ('Where water collects', 'which places flood first\nand how deep'),
        ('Which surges matter', 'the surge and storm tide\nthat overtop the fence'),
        ('Design values', 'canteen outlet size;\nraise of the east fence'),
        ('Evidence status', 'what is measured, validated,\nor model output only')]),
]

W, H = 6.6, 3.72
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
colw, gap, x0 = 1.46, 0.19, 0.06
top = H - 0.08; head_h = 0.32; box_h = 0.72; box_gap = 0.11
for i, (head, fill, edge, boxes) in enumerate(COLS):
    x = x0 + i * (colw + gap)
    ax.add_patch(FancyBboxPatch((x, top - head_h), colw, head_h, boxstyle='round,pad=0,rounding_size=0.06',
                                fc=edge, ec=edge, lw=0))
    ax.text(x + colw / 2, top - head_h / 2, head, ha='center', va='center', color='white', fontsize=7.6, weight='bold')
    for j, (title, body) in enumerate(boxes):
        y = top - head_h - 0.12 - (j + 1) * box_h - j * box_gap
        ax.add_patch(FancyBboxPatch((x, y), colw, box_h, boxstyle='round,pad=0,rounding_size=0.05',
                                    fc=fill, ec=edge, lw=0.8))
        ax.text(x + 0.08, y + box_h - 0.12, title, ha='left', va='top', color=INK, fontsize=6.5, weight='bold')
        ax.text(x + 0.08, y + box_h - 0.29, body, ha='left', va='top', color=MUTED, fontsize=5.6, linespacing=1.25)
    if i < 3:
        xa = x + colw + 0.025; xb = x + colw + gap - 0.025
        ymid = top - head_h - 0.12 - 2 * box_h - 1.5 * box_gap
        ax.add_patch(FancyArrowPatch((xa, ymid), (xb, ymid), arrowstyle='simple,head_length=6,head_width=8,tail_width=3',
                                     color='#9aa5b1', lw=0, mutation_scale=1))
fig.savefig(ROOT+'/fig/F_overview.png', dpi=300)
print('saved')
