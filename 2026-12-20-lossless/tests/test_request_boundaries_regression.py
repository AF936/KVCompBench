from pathlib import Path
import sys,tempfile,importlib.util
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'benchmark'));from compression_framework import kv_pages as module
with tempfile.TemporaryDirectory() as folder:
 root=Path(folder)
 for offsets in [[0,5,12],[0,0,5,12]]:
  for dtype in [torch.bfloat16,torch.float8_e4m3fn,torch.float8_e5m2]:
   data=torch.arange(2*12*16).reshape(2,12,16).float().to(dtype);v={'data':data,'request_row_offsets':offsets}
   if dtype!=torch.bfloat16:v['scale']=torch.ones(2,12,1)
   path=root/('sample_'+str(len(offsets))+'_'+str(dtype)+'.pt');torch.save(v,path);pages=module.Pages(path,dict(layout='kv',axes='layer,token,latent',page_tokens='4',kv_semantics='shared',block_bytes=128))
   assert len(pages)==8
   total=0
   for i in range(len(pages)):
    d=pages.descriptor(i);request=d['coordinates']['request'];assert offsets[request]<=d['token_start']<d['token_stop']<=offsets[request+1]
    raw=pages[i];assert len(raw)==d['raw_bytes'];assert b''.join(pages.split_page(i,raw))==raw;total+=len(raw)
   assert total==data.numel()*data.element_size()+(v['scale'].numel()*4 if 'scale' in v else 0)
 for number,offsets in enumerate([[0,4,11],[0,7,6,12],[0,5.0,12]]):
  torch.save(dict(data=torch.zeros(2,12,16,dtype=torch.bfloat16),request_row_offsets=offsets),root/('bad'+str(number)+'.pt'))
  try:module.Pages(root/('bad'+str(number)+'.pt'),dict(layout='kv',axes='layer,token,latent',page_tokens='4',block_bytes=128))
  except ValueError:pass
  else:raise AssertionError(offsets)
print('PASS request boundaries, empty requests, BF16/E4/E5 scale byte coverage and malformed offsets')
