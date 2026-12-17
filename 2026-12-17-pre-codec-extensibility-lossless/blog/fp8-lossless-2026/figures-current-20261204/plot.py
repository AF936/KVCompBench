from pathlib import Path
import json,xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
out=Path(__file__).resolve().parent
d=json.loads((out/'analysis.json').read_text(encoding='utf-8'))
datasets=['common_qwen_fp8_e4m3fn','common_qwen_fp8_e5m2','common_deepseek_fp8_e4m3fn','common_deepseek_fp8_e5m2']
labels=['Qwen E4M3FN','Qwen E5M2','DeepSeek E4M3FN','DeepSeek E5M2']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.titlesize':18,'axes.labelsize':15,'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':13,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'figure.facecolor':'white','axes.facecolor':'white','svg.fonttype':'path'})
def save(fig,name):
 for ext in ['svg','png']:fig.savefig(out/(name+'.'+ext),dpi=300,bbox_inches='tight',facecolor='white')
 plt.close(fig)
fig,ax=plt.subplots(figsize=(13,5.8));x=np.arange(4)
for i,c in enumerate(['zstd:1','zstd:3','zstd:9','lz4','snappy']):
 vals=[100*(1-1/next(n['compression_ratio'] for n in d['native'] if n['dataset']==ds and n['codec']==c)) for ds in datasets]
 bars=ax.bar(x+(i-2)*.15,vals,.14,color=['#7a97bf','#23486b','#c16637','#439684','#c49a37'][i],label=c)
 if c=='zstd:3':ax.bar_label(bars,fmt='%.1f%%',padding=5,fontsize=13,fontweight='bold')
ax.axhline(0,color='#52616d',lw=1);ax.set_xticks(x,labels);ax.set_ylabel('Stored bytes saved (%)');ax.set_ylim(-3,35);ax.grid(axis='y',alpha=.17);ax.legend(ncol=5,frameon=False,loc='upper center');fig.tight_layout();save(fig,'scaled_fp8_savings')
codecs=sorted({p['codec'] for p in d['pairs']});colors=dict(zip(codecs,plt.get_cmap('tab10').colors))
short={'lc-bit2-rle-cpu-gpu':'LC bit2 RLE','lc-bit4-rle-cpu-gpu':'LC bit4 RLE','lc-tupl4-rre-clog-cpu-gpu':'LC tuple','zlib':'zlib (default)'}
def family(config):
 parts=set(config.split('-'));prediction=bool({'xor','delta'}&parts)
 return 'Layout only' if not prediction else 'Prediction + layout' if parts-{'xor','delta'} else 'Prediction only'
markers={'Layout only':'o','Prediction only':'^','Prediction + layout':'D'}
fig,axes=plt.subplots(2,2,figsize=(13,10));titles={};count=0
for ax,ds,label in zip(axes.flat,datasets,labels):
 ps=[p for p in d['pairs'] if p['dataset']==ds];ax.axvspan(1,1.6,color='#e8f4ee',zorder=0);ax.axvline(1,color='#616d78',ls='--',lw=1.2);ax.axhline(0,color='#616d78',ls='--',lw=1.2)
 for p in ps:
  gid='pair-'+str(count);count+=1
  artist=ax.scatter(p['balanced_relative'],p['saved_pp'],s=80,color=colors[p['codec']],marker=markers[family(p['config'])],edgecolors='white',linewidths=.65,alpha=.9,zorder=3);artist.set_gid(gid)
  titles[gid]=f"{label}; codec: {p['codec']}; transform: {p['config']}; extra savings: {p['saved_pp']:.3f} pp; proxy/native: {p['balanced_relative']:.4f}; encode/native: {p['enc_relative']:.4f}; decode/native: {p['dec_relative']:.4f}"
 ax.set_xscale('log');ax.set_xlim(.0001,1.6);ax.set_ylim(-10,19);ax.set_title(f'{label}  (n={len(ps)})',loc='left',pad=12);ax.set_xlabel('Recorded codec-rate proxy / native',labelpad=8);ax.set_ylabel('Extra storage savings (pp)',labelpad=8);ax.grid(alpha=.16)
fig.subplots_adjust(left=.10,right=.99,top=.96,bottom=.26,hspace=.46,wspace=.30)
legend=fig.legend(handles=[Line2D([],[],marker='o',linestyle='',color=colors[c],markersize=9,label=short.get(c,c)) for c in codecs],title='COLOR = CODEC',ncol=5,loc='lower center',bbox_to_anchor=(.53,.105),frameon=False,columnspacing=1.1);fig.add_artist(legend)
fig.legend(handles=[Line2D([],[],marker=m,color='#52616d',linestyle='',markersize=9,label=f) for f,m in markers.items()],title='SHAPE = TRANSFORM FAMILY',ncol=3,loc='lower center',bbox_to_anchor=(.53,.015),frameon=False)
save(fig,'scaled_fp8_tradeoff')
ns='http://www.w3.org/2000/svg';p=out/'scaled_fp8_tradeoff.svg';tree=ET.parse(p)
for elem in tree.iter():
 if elem.attrib.get('id') in titles:
  title=ET.Element('{'+ns+'}title');title.text=titles[elem.attrib['id']];elem.insert(0,title)
ET.register_namespace('',ns);tree.write(p,encoding='utf-8',xml_declaration=True);assert count==len(d['pairs'])==129
fig,axes=plt.subplots(1,2,figsize=(13,5.8))
for ax,key,label in zip(axes,['enc_relative','dec_relative'],['CPU encoding','GPU decoding']):
 values=[c[key] for c in d['cases']];bars=ax.bar(x,values,color='#c16637',width=.6);ax.set_yscale('log');ax.set_ylim(.0001,2);ax.axhline(1,color='#23486b',ls='--',lw=1.4,label='Native codec = 1×');ax.set_xticks(x,['Qwen\nE4M3FN','Qwen\nE5M2','DeepSeek\nE4M3FN','DeepSeek\nE5M2']);ax.set_title(label,loc='left',pad=12);ax.set_ylabel('Recorded rate / native (log scale)');ax.bar_label(bars,labels=[f'{100*v:.1f}%' for v in values],padding=6,fontsize=14);ax.legend(frameon=False,loc='upper right');ax.grid(axis='y',alpha=.17)
fig.tight_layout(w_pad=2.5);save(fig,'scaled_fp8_autoselection')
