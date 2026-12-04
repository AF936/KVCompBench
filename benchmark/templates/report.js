const rows=__ROWS__, aggregateRows=__AGGREGATE_ROWS__;
const csv=__CSV__, aggregateCsv=__AGGREGATE_CSV__, omitted=__UNAVAILABLE__;
document.querySelector('#unavailable').textContent=Object.entries(omitted).map(([name,reason])=>name+': '+reason).join('\n')||'无 / None';
const metric=document.querySelector('#metric'),route=document.querySelector('#route'),table=document.querySelector('#heatmap');
const decoder=document.querySelector('#decoder'),storage=document.querySelector('#storage'),view=document.querySelector('#view');
for(const dtype of new Set(rows.map(r=>r.source_dtype||r.storage_dtype||'bf16'))){const option=document.createElement('option');option.value=dtype;option.textContent=({bf16:'BF16',fp8_e4m3fn:'FP8 E4M3FN',fp8_e5m2:'FP8 E5M2'})[dtype]||dtype;storage.append(option)}
const toGBs = value => value * 1048576 / 1e9;
const formatGBs = value => Number.isFinite(value) ? toGBs(value).toFixed(3)+' GB/s' : '—';
const bytesText = n => n<1024?n.toLocaleString()+' B':n<1048576?(n/1024).toFixed(2)+' KiB':n<1073741824?(n/1048576).toFixed(2)+' MiB':(n/1073741824).toFixed(2)+' GiB';
const usText = n => Number.isFinite(n)?n.toLocaleString(undefined,{maximumFractionDigits:2})+' μs':'—';
function describeBatch(value,fallback,name){
if(!value)return name+' '+(fallback||'?')+'（配置，实测批量未知）';
let text=name+' '+value.regular;if(value.tail!==null)text+='（末次 '+value.tail+'）';if(value.irregular)text+=' · 中途也有不足整批';return text;
}
function batchLabel(row){return row.scope==='source'?'完整组件覆盖 '+row.components_measured+'/'+row.components_expected+' · 按累计耗时加权':describeBatch(row.encode_batch_display,row.encode_batch_requested_blocks,'编码批')+' ｜ '+describeBatch(row.decode_batch_display,row.decode_batch_blocks,'解码批');}
const DEVICE_SUFFIX=/-(cpu-gpu|gpu|cpu)$/;
function codecStem(name){if(/^loomkv(?:-|$)/i.test(name))return 'loomkv';return String(name).replace(/-repro-[a-z0-9]+$/i,'').replace(DEVICE_SUFFIX,'');}
function prettyStem(stem){
 if(stem==='loomkv')return 'LoomKV';
 const level=stem.match(/^([a-z0-9]+):(\d+)$/i);
 if(level){const names={zstd:'Zstd',zlib:'zlib',lzma:'LZMA',gzip:'gzip'};return (names[level[1].toLowerCase()]||level[1])+' '+level[2];}
 const known={bz2:'bzip2',gzip:'gzip',lz4:'LZ4',lzma:'LZMA',snappy:'Snappy',zlib:'zlib',identity:'Identity',openzl:'OpenZL',zipnn:'ZipNN',huff0:'Huff0',fse:'FSE','delta-zstd':'Delta Zstd',streamvbyte:'StreamVByte',splitzip:'SplitZip'};
 if(known[stem])return known[stem];
 if(stem.startsWith('nvcomp-')){const rest=stem.slice(7);const nv={ans:'ANS',bitcomp:'Bitcomp',cascaded:'Cascade',deflate:'Deflate',gdeflate:'GDeflate',gzip:'gzip',lz4:'LZ4',snappy:'Snappy',zstd:'Zstd'};return 'nv '+(nv[rest]||rest);}
 if(stem.startsWith('lc-')){const rest=stem.slice(3);const lc={'bit2-rle':'bit2','bit4-rle':'bit4',search:'search','tupl4-rre-clog':'tupl4'};return 'LC '+(lc[rest]||rest);}
 return stem;
}
function variantMark(name){if(/^loomkv(?:-|$)/i.test(name))return '';if(/-cpu-gpu$/.test(name))return '·双';if(/-gpu$/.test(name))return '·G';if(/-cpu$/.test(name))return '·C';return '';}
function codecLabel(name,peers){const stem=prettyStem(codecStem(name));if(!peers)return stem;const group=peers.filter(n=>prettyStem(codecStem(n))===stem);if(group.length<2)return stem;const mark=variantMark(name);return mark?stem+mark:stem;}
function datasetLabel(name){const raw=String(name).replace(/^common_/,'');const model=raw.startsWith('qwen')?'Qwen-3.8-27B':raw.startsWith('deepseek')?'DeepSeek-v4.1-flash':'';if(!model)return raw;const dtype=raw.endsWith('_bf16')?'bf16':raw.includes('e4m3')?'FP8 E4M3':raw.includes('e5m2')?'FP8 E5M2':'';return dtype&&!(model.startsWith('DeepSeek')&&dtype==='bf16')?model+' ('+dtype+')':model;}
function heatColor(t){const stops=[[248,250,252],[210,219,254],[130,133,244],[123,121,174]];t=Math.max(0,Math.min(1,t));const x=t*(stops.length-1),i=Math.min(stops.length-2,Math.floor(x)),f=x-i;const rgb=stops[i].map((v,j)=>Math.round(v+(stops[i+1][j]-v)*f));const L=rgb[0]*.2126+rgb[1]*.7152+rgb[2]*.0722;return ['rgb('+rgb.join(',')+')',L<150?'#ffffff':'#0f172a'];}
function render(){
const source=view.value==='source', pool=source?aggregateRows:rows;
const selected=pool.filter(r=>(route.value==='all'||r.execution_path===route.value)&&(storage.value==='all'||(r.source_dtype||r.storage_dtype||'bf16')===storage.value)&&r.execution_path.split('-').pop()===decoder.value);
const data=selected.filter(r=>Number.isFinite(r[metric.value])),names=[...new Set(data.map(r=>r.codec))],datasets=[...new Set(selected.map(r=>r.dataset))];
const finite=data.map(r=>r[metric.value]),max=finite.length?Math.max(...finite):0,min=finite.length?Math.min(...finite):0;
const isTime=metric.value.endsWith('_time_us'),isCR=metric.value==='compression_ratio';
const valueText=n=>isCR?n.toFixed(2)+'×':isTime?n.toLocaleString(undefined,{maximumFractionDigits:2}):toGBs(n).toFixed(3);
const incomplete=source?selected.filter(r=>!r.coverage_complete):[];
document.querySelector('#coverage').textContent=source?'完整覆盖才计算整份数值；当前有 '+incomplete.length+' 个组合缺少组件。'+incomplete.map(r=>datasetLabel(r.dataset)+' / '+r.codec+' / '+r.execution_path+' '+(r.coverage_note||('缺少 '+r.missing_components.join(', ')))).join('；'):'';
table.replaceChildren();
if(!names.length){table.createCaption().textContent='当前筛选没有完整覆盖的实测数值';document.querySelector('#scale').textContent='';return;}
const head=table.createTHead().insertRow();let h=document.createElement('th');h.textContent=source?'整份 KV / Codec':'组件 / Codec';head.append(h);
for(const name of names){const th=document.createElement('th');const info=data.find(r=>r.codec===name);const label=document.createElement('span');label.className='codec-name';label.textContent=codecLabel(name,names);th.append(label);th.title=[name,info&&info.codec_note].filter(Boolean).join('\n');head.append(th);}
const body=table.createTBody();for(const dataset of datasets){const tr=body.insertRow(),th=document.createElement('th');const info=selected.find(r=>r.dataset===dataset&&r.coverage_complete!==false)||selected.find(r=>r.dataset===dataset);const rowName=document.createElement('span');rowName.className='row-name';rowName.textContent=datasetLabel(dataset);th.append(rowName);th.title=datasetLabel(dataset)+(info?'\n'+(source?'共 '+info.components_expected+' 个组件':'总量 '+bytesText(info.raw_bytes)):'');tr.append(th);
for(const name of names){const r=data.find(r=>r.dataset===dataset&&r.codec===name),td=tr.insertCell();if(!r){td.textContent='/';const partial=selected.find(r=>r.dataset===dataset&&r.codec===name);td.title=partial&&partial.missing_components?'缺少组件：'+partial.missing_components.join(', '):'该路径没有实测结果';continue;}
const v=r[metric.value],normal=max>min?(v-min)/(max-min):0.5,t=isTime?1-normal:normal;
td.textContent=valueText(v);const paint=heatColor(t);td.style.background=paint[0];td.style.color=paint[1];td.tabIndex=0;
const batch=document.createElement('small');batch.className='batch-info';batch.textContent=batchLabel(r);td.append(batch);
if(r.lc_pipeline){const chosen=document.createElement('small');chosen.textContent='LC '+r.lc_pipeline+' · '+(r.lc_mode==='fixed'?'固定流水线（无搜索）':'搜索 '+Number(r.lc_search_seconds).toFixed(2)+' s · 校准 '+r.lc_calibration_pages+' 页（不计入实测）');td.append(chosen);}
const latency=document.createElement('small');latency.className='latency-info';latency.textContent=bytesText(r.raw_bytes)+' · 编码 '+usText(r.encode_time_us)+' · 解码 '+usText(r.decode_time_us);td.append(latency);
let text=`${datasetLabel(dataset)} · ${name} · ${r.execution_path}
${batchLabel(r)}
压缩比：${r.compression_ratio.toFixed(4)}× ｜ 编码：${formatGBs(r.encode_mib_s)} ｜ 解码：${formatGBs(r.decode_mib_s)}
原始：${bytesText(r.raw_bytes)}（${r.raw_bytes.toLocaleString()} 字节） ｜ 压缩后：${bytesText(r.compressed_bytes)}
累计编码耗时：${usText(r.encode_time_us)} ｜ 累计解码耗时：${usText(r.decode_time_us)}
累计编码页面耗时：${usText(r.encode_page_time_us)} ｜ 累计解码页面耗时：${usText(r.decode_page_time_us)}
无损校验：${r.verified_blocks.toLocaleString()} / ${r.blocks.toLocaleString()} 页
耗时由原始字节数与已有吞吐反算，表示组件所有调用的累计耗时；不表示单次调用延迟。`;
if(source)text+='\n汇总覆盖：'+r.components_measured+'/'+r.components_expected+'；原始和压缩字节分别相加，吞吐按总字节数除以累计耗时计算。';
else text+='\n源数据：'+datasetLabel(r.source_dataset)+' ｜ 实际平均页：'+bytesText(r.actual_mean_page_bytes)+' ｜ 目标满页：'+bytesText(r.block_bytes);
if(r.encode_batch_policy||r.decode_batch_policy)text+='\nBatch policy: encode='+r.encode_batch_policy+'; decode='+r.decode_batch_policy;
if(r.batch_selection)text+='\nBatch selection: '+r.batch_selection;
if(r.storage_dtype)text+='\n载荷格式：'+r.storage_dtype+(r.page_format?' ｜ 页面格式：'+r.page_format:'');
if(r.codec_note)text+='\nCodec 备注：'+r.codec_note;text+='\n计时口径：'+r.timing_note;td.title=text;td.setAttribute('aria-label',text);for(const e of ['mouseenter','focus','click'])td.addEventListener(e,()=>document.querySelector('#detail').textContent=text);
}}
document.querySelector('#scale').textContent=`当前色标范围：${valueText(min)} — ${valueText(max)}。${isTime?'耗时越低越好。':'吞吐与压缩比越高越好。'}`;
}
metric.onchange=route.onchange=decoder.onchange=storage.onchange=view.onchange=render;render();
document.querySelector('#download').onclick=()=>{const summary=view.value==='source',url=URL.createObjectURL(new Blob(['\ufeff'+(summary?aggregateCsv:csv)],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download=summary?'source-summary.csv':'result.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.querySelectorAll('.site-nav a').forEach(a=>{if(a.getAttribute('href')===(location.pathname.split('/').pop()||'index.html'))a.setAttribute('aria-current','page');});
