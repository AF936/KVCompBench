from pathlib import Path
import tempfile,sys,configparser,json
import torch
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'benchmark/compression_framework'),str(root)]
from page_alignment import aligned_dataset_configs
from kv_pages import Pages
with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
 tmp=Path(tmp);c=configparser.ConfigParser();c['benchmark']={'lcm_bf16':'32','lcm_fp8':'0'};c['benchmark_datasets']={}
 expected={}
 for model in ['ds','qwen']:
  for kind,dtype in [('bf16',torch.bfloat16),('fp8_e4m3fn',torch.float8_e4m3fn),('fp8_e5m2',torch.float8_e5m2)]:
   name=model+'_'+kind+'.pt'
   if model=='ds':
    shapes={'window':(2,13,512),'c4':(1,4,512),'c128':(1,2,512),'index':(1,4,128)};cache={};offsets={'window':[0,5,13],'c4':[0,1,4],'c128':[0,1,2],'index':[0,1,4]}
    for component,shape in shapes.items():
     if kind=='fp8_e4m3fn':
      if component!='index':
       cache[component+'.fp8']=torch.zeros(shape[:-1]+(448,)).to(dtype);cache[component+'.rope']=torch.zeros(shape[:-1]+(64,),dtype=torch.bfloat16);cache[component+'.scales']=torch.ones(shape[:-1]+(7,),dtype=torch.uint8)
      else:
       cache['index.fp8']=torch.zeros(shape).to(dtype);cache['index.scales']=torch.ones(shape[:-1]+(1,),dtype=torch.float32)
     else:cache[component]=torch.zeros(shape).to(dtype)
    value={'kv_cache':cache,'request_row_offsets':offsets}
    sizes={'window':128,'c4':128,'c128':128,'index':512} if kind=='bf16' else {'window':224,'c4':224,'c128':224,'index':992} if kind=='fp8_e4m3fn' else {'window':256,'c4':256,'c128':256,'index':1024}
    expected[name]=sum(t.numel()*t.element_size() for t in cache.values())
   else:
    tensor=torch.zeros(2,2,2,7,8,128).to(dtype);scales=torch.ones(2,2)
    value={'kv_cache':tensor,'kv_scales':scales,'axes':['layer','key_or_value','request','token','kv_head','head_dim']};sizes={'default':32 if kind=='bf16' else 64}
    expected[name]=tensor.numel()*tensor.element_size()+scales.numel()*scales.element_size()
   torch.save(value,tmp/name);c['benchmark_datasets'][name]='131072';c['dataset:'+name]={'layout':'kv','native_kv':'true','dtype':kind,'component_page_tokens':json.dumps(sizes),'page_tokens':'1'}
 settings=tmp/'settings.ini'
 with settings.open('w') as f:c.write(f)
 layouts=aligned_dataset_configs(settings,tmp);assert len(layouts)==18
 totals={name:0 for name in expected}
 for name,layout in layouts.items():
  pages=Pages(tmp/layout['source_file'],layout)
  for i in range(len(pages)):
   raw=pages[i];d=pages.descriptor(i);assert len(raw)==d['raw_bytes'];assert b''.join(pages.split_page(i,raw))==raw;totals[layout['source_file']]+=len(raw)
  if not pages.shared:
   assert pages.block_bytes<=131072
   if layout['dtype']=='bf16':assert pages.block_bytes==131072
 assert totals==expected,(totals,expected)
print('PASS native BF16/E4/E5 layouts, 18 components, request tails, mixed planes, shared scales counted once, exact source byte coverage')
