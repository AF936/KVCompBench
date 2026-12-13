"use strict";
function validateResults(report){
 if(!report||report.schema!=='kvcompbench.results.v1')throw Error('Select a benchmark results.json file (kvcompbench.results.v1)');
 if(!['raw','preprocessing'].includes(report.mode))throw Error('Unknown benchmark mode');
 for(const name of ['groups','datasets','configs','native_records','tables'])if(!Array.isArray(report[name]))throw Error('Missing result field: '+name);
 if(typeof report.encode_weight!=='number'||report.encode_weight<0||report.encode_weight>1)throw Error('Invalid encode_weight');
 if(report.raw_only!==(report.mode==='raw'))throw Error('Mode and raw_only disagree');
 const seen=new Set();
 for(const g of report.groups){
  if(typeof g.dataset!=='string'||!['CPU-CPU','CPU-GPU','GPU-GPU','GPU-CPU'].includes(g.route)||!Array.isArray(g.points))throw Error('Invalid dataset or execution path');
  const key=JSON.stringify([g.dataset,g.route]);if(seen.has(key))throw Error('Duplicate dataset and execution path');seen.add(key);
  for(const p of g.points){if(typeof p.codec!=='string'||typeof p.config!=='string')throw Error('Invalid measurement label');for(const k of ['cr','enc','dec','tp'])if(typeof p[k]!=='number'||!Number.isFinite(p[k])||p[k]<=0)throw Error('Invalid measurement value '+k);}
 }
 for(const d of report.datasets)if(typeof d.id!=='string'||!Array.isArray(d.routes))throw Error('Invalid dataset metadata');
 return report;
}
function defaultPublishedIndex(entries){
 if(!Array.isArray(entries)||!entries.length)return -1;
 const preprocessing=entries.findIndex(entry=>entry?.mode==='preprocessing');
 return preprocessing>=0?preprocessing:0;
}
function mergeLocalReports(items){
 if(!Array.isArray(items)||!items.length)throw Error('Select at least one result');
 const reports=items.map(item=>validateResults(item.report));
 const bases=items.map((item,index)=>String(item.source||item.label||('Result '+(index+1))));
 const totals=new Map(),used=new Map();
 bases.forEach(base=>totals.set(base,(totals.get(base)||0)+1));
 const sources=bases.map(base=>{
  const current=(used.get(base)||0)+1;used.set(base,current);
  return totals.get(base)>1?base+' #'+current:base;
 });
 const merged={schema:'kvcompbench.results.v1',mode:'raw',encode_weight:reports[0].encode_weight,
  groups:[],configs:[],datasets:[],details:{},raw_only:true,native_records:[],tables:[],
  native_omissions:{},capabilities:[],sources:[]};
 const configs=new Set();
 reports.forEach((report,index)=>{
  const source=sources[index],datasetIds=new Map();
  merged.sources.push({label:source,mode:report.mode,datasets:report.datasets.length,groups:report.groups.length});
  report.configs.forEach(config=>configs.add(config));
  report.datasets.forEach(dataset=>{
   const id=source+' :: '+dataset.id;datasetIds.set(dataset.id,id);
   merged.datasets.push({...dataset,id,original_id:dataset.id,comparison_source:source});
  });
  const namespaced=value=>datasetIds.get(value)||source+' :: '+value;
  report.groups.forEach(group=>merged.groups.push({...group,dataset:namespaced(group.dataset),
   points:group.points.map(point=>({...point}))}));
  (report.native_records||[]).forEach(record=>merged.native_records.push({...record,dataset:namespaced(record.dataset)}));
  (report.tables||[]).forEach(table=>merged.tables.push({...table,dataset:namespaced(table.dataset)}));
  (report.capabilities||[]).forEach(item=>merged.capabilities.push(item.dataset===undefined?{...item}:{...item,dataset:namespaced(item.dataset)}));
  Object.entries(report.native_omissions||{}).forEach(([key,value])=>{merged.native_omissions[source+' :: '+key]=value;});
  Object.entries(report.details||{}).forEach(([key,value])=>{merged.details[source+' :: '+key]=value;});
 });
 merged.mode=reports.every(report=>report.mode==='raw')?'raw':'preprocessing';
 merged.raw_only=merged.mode==='raw';
 merged.configs=[...configs];
 return validateResults(merged);
}
if(typeof module!=='undefined')module.exports={validateResults,defaultPublishedIndex,mergeLocalReports};
if(typeof document!=='undefined'){
 const el=id=>document.getElementById(id);
 const status=el('status'),frame=document.querySelector('iframe'),input=el('files'),select=el('show-results');
 let active='show',version=0,entries=[],templatePromise;
 const cached={show:null,local:null};
 window.addEventListener('message',event=>{const d=event.data;if(event.source===frame.contentWindow&&d?.type==='kvbench-height'&&Number.isFinite(d.height)&&d.height>0&&d.height<200000)frame.style.height=Math.max(400,d.height)+'px';});
 const reset=()=>{frame.srcdoc='';frame.hidden=true;};
 const switchTab=source=>{
  active=source;version++;reset();
  for(const name of ['show','local']){el(name+'-panel').hidden=name!==source;el(name+'-tab').setAttribute('aria-selected',String(name===source));}
  if(cached[source])render(cached[source].report,cached[source].label);
  else status.textContent=source==='local'?'Add one or more local results.json files.':entries.length?'Select a published experiment.':'No published experiments。';
 };
 async function render(report,label){
  const ticket=++version;
  if(!report.groups.length){reset();status.textContent='No full performance measurements. Input metadata and validation status are available in results.json.';return;}
  try{
  templatePromise??=fetch('template.html').then(async r=>{if(!r.ok)throw Error('Unable to load report template');return r.text();}).catch(e=>{templatePromise=null;throw e;});
  const template=await templatePromise;if(ticket!==version)return;
  const embedded=template.replace('<header class="page-head">','<header class="page-head" style="display:none">');
  const documentSource=embedded.replace('__REPORT_DATA__',()=>JSON.stringify(report).replace(/</g,'\\u003c'));frame.hidden=false;frame.srcdoc=documentSource.replace('</html>', '<script>const sendHeight=()=>parent.postMessage({type:"kvbench-height",height:Math.ceil(document.querySelector("main").getBoundingClientRect().height+40)},"*");new ResizeObserver(sendHeight).observe(document.querySelector("main"));window.addEventListener("load",sendHeight);setTimeout(sendHeight,200);</script></html>');frame.hidden=false;
  status.textContent=label+' · '+report.groups.length+' groups · '+report.datasets.length+' input datasets';
  }catch(e){if(ticket===version){reset();status.textContent='Unable to display: '+e.message;}}
 }
 el('show-tab').onclick=()=>switchTab('show');
 el('local-tab').onclick=()=>switchTab('local');
 const localReports=[],localSelect=el('local-results'),
  mergeList=el('local-merge-list'),mergeNote=el('merge-note'),mergeButton=el('open-merge'),selectAll=el('select-all');
 let localGeneration=0,localQueue=Promise.resolve();
 function localReportLabel(fileName,report,index){
  const names=report.datasets.slice(0,2).map(d=>d.input_collection?.name||d.display_name||d.id).join(', ');
  return fileName+' — '+(names||report.mode)+(report.datasets.length>2?' +'+(report.datasets.length-2)+' more':'')+' ['+(index+1)+']';
 }
 function openLocal(){
  const item=localReports[Number(localSelect.value)];if(!item)return;
  cached.local=item;if(active==='local')return render(item.report,item.label);
 }
 function updateMergeControls(){
  const count=localReports.filter(item=>item.mergeSelected).length;
  mergeButton.disabled=count<1;
  mergeNote.textContent=!localReports.length?'No reports available yet. Upload local files or use a published experiment.':count===0?'Select one or more reports.':count===1?'1 selected report will open as-is. Select more to combine.':count+' selected reports will be combined independently.';
 }
 function renderMergeList(){
  selectAll.disabled=!localReports.length;
  selectAll.textContent=localReports.length&&localReports.every(item=>item.mergeSelected)?'Clear selection':'Select all';
  const rows=localReports.map((item,index)=>{
   const row=document.createElement('label'),checkbox=document.createElement('input'),label=document.createElement('span');
   row.className='merge-choice';checkbox.type='checkbox';checkbox.checked=!!item.mergeSelected;
   checkbox.onchange=()=>{item.mergeSelected=checkbox.checked;renderMergeList();};
   label.textContent=item.label;row.append(checkbox,label);return row;
  });
  if(!rows.length){const empty=document.createElement('p');empty.className='merge-empty';empty.textContent='No local reports yet.';rows.push(empty);}
  mergeList.replaceChildren(...rows);
  updateMergeControls();
 }
 function updateLocalList(){
  const previous=Number(localSelect.value);
  localSelect.replaceChildren(...localReports.map((item,i)=>new Option(item.label,String(i))));
  if(localReports.length&&Number.isInteger(previous)&&previous>=0&&previous<localReports.length)localSelect.value=String(previous);
  el('local-selection').hidden=!localReports.length;el('open').disabled=!localReports.length;
  renderMergeList();
 }
 function openMerged(){
  const selected=localReports.filter(item=>item.mergeSelected);
  if(!selected.length)return;
  const single=selected.length===1,report=single?selected[0].report:mergeLocalReports(selected),
   label=single?selected[0].label:'Merged '+selected.length+' selected reports';
  cached.local={report,label};if(active==='local')return render(report,label);
 }
 selectAll.onclick=()=>{
  const select=!localReports.every(item=>item.mergeSelected);
  localReports.forEach(item=>{item.mergeSelected=select;});renderMergeList();
 };
 mergeButton.onclick=openMerged;
 renderMergeList();
 el('clear').onclick=()=>{version++;localGeneration++;localReports.length=0;cached.local=null;updateLocalList();reset();input.value='';el('local-note').textContent='';status.textContent='Local results cleared.';};
 async function importLocal(files,generation){
  if(generation!==localGeneration)return;
  let added=0;const errors=[],first=localReports.length;
  for(const file of files){try{
   if(file.size>100*1024*1024)throw Error('File exceeds 100 MiB');
   const report=validateResults(JSON.parse((await file.text()).replace(/^\uFEFF/,'')));
   if(generation!==localGeneration)return;
   const label=localReportLabel(file.name,report,localReports.length);
   localReports.push({report,label,source:file.name,mergeSelected:true});added++;
  }catch(e){errors.push(file.name+': '+e.message);}}
  if(generation!==localGeneration)return;
  updateLocalList();
  el('local-note').textContent=added+' added · '+localReports.length+' imported report'+(localReports.length===1?'':'s')+(errors.length?'. Skipped '+errors.join('; '):'');
  if(added){localSelect.value=String(first);await openLocal();}
 }
 function addLocal(files){
  const batch=Array.from(files),generation=localGeneration;if(!batch.length)return;
  localQueue=localQueue.then(()=>importLocal(batch,generation)).catch(e=>{if(generation===localGeneration)el('local-note').textContent='Import failed: '+e.message;});
 }
 el('open').onclick=openLocal;localSelect.onchange=openLocal;
 input.onchange=()=>{addLocal(input.files);input.value='';};
 const drop=el('drop-zone');drop.onclick=()=>input.click();drop.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();input.click();}};
 drop.ondragover=e=>e.preventDefault();drop.ondrop=e=>{e.preventDefault();addLocal(e.dataTransfer.files);};
 async function fetchPublished(item){
  const url=new URL('show/'+item.file.split('/').map(encodeURIComponent).join('/'),location.href);
  const base=new URL('show/',location.href);if(url.origin!==base.origin||!url.pathname.startsWith(base.pathname))throw Error('Invalid result path');
  const response=await fetch(url);if(!response.ok)throw Error('Unable to load experiment');
  return validateResults(JSON.parse((await response.text()).replace(/^\uFEFF/,'')));
 }
 async function openShow(){
  const item=entries[Number(select.value)];if(!item)return;
  const ticket=++version;status.textContent='Loading '+item.title+'…';
  try{
   const report=await fetchPublished(item);if(ticket!==version||active!=='show')return;
   cached.show={report,label:item.title,file:item.file};await render(report,item.title);
  }catch(e){if(ticket===version){reset();status.textContent='Unable to display: '+e.message;}}
 }
 async function usePublishedAsLocal(){
  const item=entries[Number(select.value)];if(!item)return;
  const button=el('show-to-local'),original=button.textContent;button.disabled=true;button.textContent='Adding…';
  try{
   const report=cached.show?.file===item.file?cached.show.report:await fetchPublished(item);
   let index=localReports.findIndex(local=>local.publishedFile===item.file);
   if(index<0){
    const label=localReportLabel('Published: '+item.title,report,localReports.length);
    localReports.push({report,label,source:item.title,publishedFile:item.file,mergeSelected:true});
    index=localReports.length-1;updateLocalList();
    el('local-note').textContent='Copied the selected published results.json to Local results only.';
   }else el('local-note').textContent='Published experiment is already in Local results.';
   localSelect.value=String(index);cached.local=localReports[index];switchTab('local');
  }catch(e){status.textContent='Unable to add published experiment: '+e.message;}
  finally{button.textContent=original;button.disabled=!entries.length;}
 }
 el('open-show').onclick=openShow;
 el('show-to-local').onclick=usePublishedAsLocal;
 select.onchange=openShow;
 async function loadShow(){
  try{
   const response=await fetch('show/index.json');if(!response.ok)throw Error('Experiment list unavailable');
   const catalog=await response.json();if(catalog.schema!=='kvcompbench.show.v1'||!Array.isArray(catalog.results))throw Error('Invalid experiment list');
   entries=catalog.results;
   select.replaceChildren(...entries.map((entry,i)=>new Option(entry.title,String(i))));
   select.disabled=el('open-show').disabled=el('show-to-local').disabled=!entries.length;
   const defaultIndex=defaultPublishedIndex(entries);
   if(defaultIndex>=0)select.value=String(defaultIndex);
   if(!entries.length){select.replaceChildren(new Option('No published experiments',''));el('show-note').textContent='Publish results.json under show/<experiment>/ and rebuild the website.';if(active==='show')status.textContent='No published experiments. Open local results instead.';}
   else if(active==='show')await openShow();
  }catch(e){select.replaceChildren(new Option('No published experiments',''));el('show-note').textContent='Experiment list unavailable. Rebuild the site or open local results.';if(active==='show')status.textContent='Open Local results to import results.json.';}
 }
 loadShow();
}
