import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = Path(__file__).parent
raw = json.loads((p/'raw.json').read_text())
winners = json.loads((p/'winners.json').read_text())
datasets = ['common_qwen_fp8_e4m3fn', 'common_qwen_fp8_e5m2', 'common_deepseek_fp8_e4m3fn', 'common_deepseek_fp8_e5m2']
labels = ['Qwen E4M3FN', 'Qwen E5M2', 'DeepSeek E4M3FN', 'DeepSeek E5M2']
codecs = ['zstd:1', 'zstd:3', 'zstd:9', 'lz4', 'snappy']
colors = ['#7095af', '#23486b', '#b65d34', '#73a397', '#d2a352']
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False, 'axes.labelcolor':'#1c2d3a', 'text.color':'#1c2d3a', 'axes.titleweight':'bold', 'figure.facecolor':'#f6f7f8', 'axes.facecolor':'#ffffff', 'savefig.facecolor':'#f6f7f8'})
lookup = {(r[0],r[1]): list(map(float,r[2:])) for r in raw}
def finish(fig, name, title, subtitle, note):
    fig.suptitle(title, x=.07, y=.985, ha='left', fontsize=19, fontweight='bold')
    fig.text(.07,.90,subtitle,ha='left',fontsize=11,color='#4e606e')
    fig.text(.07,.025,note,ha='left',fontsize=9,color='#4e606e')
    fig.tight_layout(rect=[.03,.07,.99,.85])
    for ext in ['png','svg']: fig.savefig(p/(name+'.'+ext),dpi=180)
    plt.close(fig)

fig,ax=plt.subplots(figsize=(12,6))
x=np.arange(4)
for i,c in enumerate(codecs):
    vals=[100*(1-1/lookup[d,c][0]) for d in datasets]
    ax.bar(x+(i-2)*.15,vals,.14,label=c,color=colors[i])
ax.axhline(0,color='#52616d',lw=1)
ax.set_xticks(x,labels);ax.set_ylabel('Storage saved (%)');ax.set_ylim(-3,32)
ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(ncol=5,loc='upper left',frameon=False)
finish(fig,'scaled_fp8_savings','Scaled FP8 still benefits from lossless compression','Raw CPU-GPU baseline · quantized data + FP32 scales','Source: frozen 4 Dec 2026 snapshot. Saved = 1 − compressed/raw; negative values mean expansion.')

fig,axes=plt.subplots(2,2,figsize=(12,9))
for ax,d,label in zip(axes.flat,datasets,labels):
    for i,c in enumerate(codecs):
        cr,enc,dec=lookup[d,c]
        ax.scatter(enc/1024,cr,s=45,color=colors[i],marker='o',label=c+' encode')
        ax.scatter(dec/1024,cr,s=55,color=colors[i],marker='^',label=c+' decode')
        ax.plot([enc/1024,dec/1024],[cr,cr],color=colors[i],alpha=.45,lw=1.5)
    ax.set_xscale('log');ax.set_xlim(.07,600);ax.set_ylim(.98,1.45)
    ax.set_title(label,loc='left');ax.set_xlabel('Throughput (GiB/s, log scale)');ax.set_ylabel('Compression ratio (×)');ax.grid(alpha=.15)
handles=[plt.Line2D([],[],color=colors[i],lw=3,label=c) for i,c in enumerate(codecs)]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.055),ncol=5,frameon=False)
finish(fig,'scaled_fp8_tradeoff','Compression and throughput are separate choices','● CPU encoding   ▲ GPU decoding · lines join the same codec, not a fitted trend','MiB/s converted to GiB/s (÷1024). Codec-call timing excludes end-to-end storage and transfer costs.')

fig,ax=plt.subplots(figsize=(12,6.5))
routes=['CPU-CPU','CPU-GPU','GPU-GPU']
for i,route in enumerate(routes):
    vals=[next(w['cr'] for w in winners if w['dataset']==d and w['route']==route) for d in datasets]
    bars=ax.bar(x+(i-1)*.24,vals,.22,label=route,color=[colors[0],colors[1],colors[2]][i])
    ax.bar_label(bars,fmt='%.3f×',padding=3,fontsize=9)
ax.set_xticks(x,labels);ax.set_ylabel('Best measured full-input ratio (×)');ax.set_ylim(0,1.7);ax.legend(ncol=3,frameon=False,loc='upper left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
finish(fig,'scaled_fp8_autoselection','AutoSelection results depend on the execution route','Highest compression ratio among available current-round full measurements','Different bars may use different codecs/transforms. Selected candidates only; not exhaustive or a speed ranking.')
print('Generated three PNG/SVG figure pairs.')
