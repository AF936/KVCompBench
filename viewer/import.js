"use strict";
function validateResults(report){
 if(!report||report.schema!=='kvcompbench.results.v1')throw Error('请选择 benchmark 生成的 results.json（kvcompbench.results.v1）');
 if(!['raw','preprocessing'].includes(report.mode))throw Error('未知的 benchmark 模式');
 for(const name of ['groups','datasets','configs','native_records','tables'])if(!Array.isArray(report[name]))throw Error('结果缺少 '+name);
 if(typeof report.encode_weight!=='number'||report.encode_weight<0||report.encode_weight>1)throw Error('无效的 encode_weight');
 if(report.raw_only!==(report.mode==='raw'))throw Error('模式与 raw_only 不一致');
 const seen=new Set();
 for(const g of report.groups){
  if(typeof g.dataset!=='string'||!['CPU-CPU','CPU-GPU','GPU-GPU','GPU-CPU'].includes(g.route)||!Array.isArray(g.points))throw Error('无效的数据集或执行路径');
  const key=JSON.stringify([g.dataset,g.route]);if(seen.has(key))throw Error('重复的数据集/路径');seen.add(key);
  for(const p of g.points){if(typeof p.codec!=='string'||typeof p.config!=='string')throw Error('无效的测量标签');for(const k of ['cr','enc','dec','tp'])if(typeof p[k]!=='number'||!Number.isFinite(p[k])||p[k]<=0)throw Error('无效的测量值 '+k);}
 }
 for(const d of report.datasets)if(typeof d.id!=='string'||!Array.isArray(d.routes))throw Error('无效的数据集说明');
 return report;
}
if(typeof module!=='undefined')module.exports={validateResults};
if(typeof document!=='undefined'){
 const el=id=>document.getElementById(id);
 const status=el('status'),frame=document.querySelector('iframe'),input=el('files'),select=el('show-results');
 let active='show',version=0,entries=[],templatePromise;
 const cached={show:null,local:null};
 const reset=()=>{frame.srcdoc='';frame.hidden=true;};
 const switchTab=source=>{
  active=source;version++;reset();
  for(const name of ['show','local']){el(name+'-panel').hidden=name!==source;el(name+'-tab').setAttribute('aria-selected',String(name===source));}
  if(cached[source])render(cached[source].report,cached[source].label);
  else status.textContent=source==='local'?'请选择自己的 results.json。':entries.length?'请选择实验。':'尚无展示结果。';
 };
 async function render(report,label){
  const ticket=++version;
  if(!report.groups.length){reset();status.textContent='该结果尚无完整性能测量；数据集信息和验证状态仍保存在 results.json 中。';return;}
  try{
  templatePromise??=fetch('template.html').then(async r=>{if(!r.ok)throw Error('无法加载报告模板');return r.text();}).catch(e=>{templatePromise=null;throw e;});
  const template=await templatePromise;if(ticket!==version)return;
  frame.srcdoc=template.replace('__REPORT_DATA__',()=>JSON.stringify(report).replace(/</g,'\\u003c'));frame.hidden=false;
  status.textContent=label+' · '+report.groups.length+' 个分组 · '+report.datasets.length+' 个输入数据集 · 模式：'+report.mode;
  }catch(e){if(ticket===version){reset();status.textContent='展示失败：'+e.message;}}
 }
 el('show-tab').onclick=()=>switchTab('show');
 el('local-tab').onclick=()=>switchTab('local');
 el('clear').onclick=()=>{version++;cached.local=null;reset();input.value='';status.textContent='已清空自己的结果。';};
 async function importLocal(file){const ticket=++version;try{
  if(!file)throw Error('请选择 results.json');if(file.size>100*1024*1024)throw Error('文件超过 100 MiB');
  const report=validateResults(JSON.parse((await file.text()).replace(/^\uFEFF/,'')));if(ticket!==version||active!=='local')return;
  cached.local={report,label:'自己的结果'};await render(report,'自己的结果');
 }catch(e){if(ticket===version){reset();status.textContent='导入失败：'+e.message;}}}
 el('open').onclick=()=>importLocal(input.files[0]);
 input.onchange=()=>importLocal(input.files[0]);
 const drop=el('drop-zone');drop.onclick=()=>input.click();drop.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();input.click();}};
 drop.ondragover=e=>e.preventDefault();drop.ondrop=e=>{e.preventDefault();importLocal(e.dataTransfer.files[0]);};
 async function openShow(){
  const item=entries[Number(select.value)];if(!item)return;
  const ticket=++version;status.textContent='正在加载 '+item.title+'…';
  try{
   const url=new URL('show/'+item.file.split('/').map(encodeURIComponent).join('/'),location.href);
   const base=new URL('show/',location.href);if(url.origin!==base.origin||!url.pathname.startsWith(base.pathname))throw Error('无效的展示路径');
   const response=await fetch(url);if(!response.ok)throw Error('无法加载实验结果');
   const report=validateResults(JSON.parse((await response.text()).replace(/^\uFEFF/,'')));if(ticket!==version||active!=='show')return;
   cached.show={report,label:item.title};await render(report,item.title);
  }catch(e){if(ticket===version){reset();status.textContent='展示失败：'+e.message;}}
 }
 el('open-show').onclick=openShow;
 select.onchange=openShow;
 async function loadShow(){
  try{
   const response=await fetch('show/index.json');if(!response.ok)throw Error('暂无展示列表');
   const catalog=await response.json();if(catalog.schema!=='kvcompbench.show.v1'||!Array.isArray(catalog.results))throw Error('无效的展示列表');
   entries=catalog.results;
   select.replaceChildren(...entries.map((entry,i)=>new Option(entry.title,String(i))));
   select.disabled=el('open-show').disabled=!entries.length;
   if(!entries.length){select.replaceChildren(new Option('暂无展示结果',''));el('show-note').textContent='完成 benchmark 后，将 results.json 放入 show/<实验名>/，重新构建网站即可展示。';if(active==='show')status.textContent='尚无展示结果，可切换到“查看自己的结果”。';}
   else if(active==='show')await openShow();
  }catch(e){select.replaceChildren(new Option('暂无展示结果',''));el('show-note').textContent='展示列表未加载。请构建网站后访问，或导入自己的结果。';if(active==='show')status.textContent='可以切换到“查看自己的结果”导入 results.json。';}
 }
 loadShow();
}
