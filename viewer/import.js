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
 const status=document.getElementById('status'),frame=document.querySelector('iframe'),input=document.getElementById('files');
 document.getElementById('clear').onclick=()=>{frame.srcdoc='';frame.hidden=true;input.value='';status.textContent='已清空。';};
 document.getElementById('open').onclick=async()=>{try{
  const file=input.files[0];if(!file)throw Error('请选择 results.json');if(file.size>100*1024*1024)throw Error('文件超过 100 MiB');
  const report=validateResults(JSON.parse(await file.text()));
  if(!report.groups.length){frame.hidden=true;status.textContent='该结果尚无完整性能测量；验证状态保存在 native_records 中。请完成完整 benchmark 后再查看性能图。';return;}
  const response=await fetch('template.html');if(!response.ok)throw Error('无法加载报告模板');const template=await response.text();
  frame.srcdoc=template.replace('__REPORT_DATA__',()=>JSON.stringify(report).replace(/</g,'\u003c'));frame.hidden=false;
  status.textContent='已导入 '+report.groups.length+' 个分组；模式：'+report.mode+'；编码权重：'+report.encode_weight+'。';
 }catch(e){frame.hidden=true;status.textContent='导入失败：'+e.message;}};
}
