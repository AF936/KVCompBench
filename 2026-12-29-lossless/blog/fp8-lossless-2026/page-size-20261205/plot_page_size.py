"""Draw eight measured series on one axes; no benchmark execution."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
run=json.loads((root/'results.json').read_text(encoding='utf-8'))
lookup={(r['dataset'],r['accounting'],r['page_tokens']):r for r in run['results']}
styles=[('common_qwen_fp8_e4m3fn.pt','Qwen E4M3FN','#2563a6','o'),
        ('common_qwen_fp8_e5m2.pt','Qwen E5M2','#cc651f','s'),
        ('common_deepseek_fp8_e4m3fn.pt','DeepSeek E4M3FN','#168268','^'),
        ('common_deepseek_fp8_e5m2.pt','DeepSeek E5M2','#9b4292','D')]
plt.rcParams.update({'font.size':16,'axes.titlesize':20,'axes.labelsize':17,
                     'xtick.labelsize':15,'ytick.labelsize':15,'svg.fonttype':'none',
                     'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(13.5,9.5))
for name,label,color,marker in styles:
    for scope,suffix,linestyle,face in [('payload_only','payload only','-',color),
                                       ('scaled_record','payload + scales','--','white')]:
        ys=[lookup[name,scope,t]['compression_ratio'] for t in run['page_tokens']]
        ax.plot(run['page_tokens'],ys,label=label+' · '+suffix,color=color,linestyle=linestyle,
                linewidth=1.4,marker=marker,markersize=4.5,markerfacecolor=face,markeredgewidth=1.0)
ax.set_xscale('log',base=2)
ax.set_xticks(run['page_tokens'],[str(t) for t in run['page_tokens']])
ax.set_xlabel('Tokens per independent page')
ax.set_ylabel('Compression ratio (original / stored bytes)')
ax.set_title('Page size and FP8 compression\nZstd-3 · full inputs · 40-byte index per page',pad=16)
ax.grid(alpha=.18)
handles,labels=ax.get_legend_handles_labels()
assert len(labels)==8 and len(set(labels))==8
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.53,.015),ncol=2,
           frameon=False,fontsize=14,handlelength=3.1,columnspacing=2.2,labelspacing=.8)
fig.subplots_adjust(left=.1,right=.98,top=.89,bottom=.30)
fig.savefig(root/'page_size_accounting.png',dpi=300)
fig.savefig(root/'page_size_accounting.svg')
plt.close(fig)
print('One axes, eight series, eight legend entries; PNG and SVG written.')
