"""Fit a GLOBAL reproduction codebook from a separate BF16 calibration tensor."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--tensor-key',default='data',help='Dotted dictionary key, e.g. kv_cache.window')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch
    value=torch.load(args.input,map_location='cpu',weights_only=True,mmap=True)
    for key in args.tensor_key.split('.'):
        if not isinstance(value,dict) or key not in value:raise ValueError('Missing tensor key: '+args.tensor_key)
        value=value[key]
    if not isinstance(value,torch.Tensor) or value.dtype!=torch.bfloat16:raise ValueError('Calibration requires BF16 tensor')
    raw=value.contiguous().view(torch.uint8).numpy().tobytes();counts=Counter(raw[1::2]);values=sorted(range(256),key=lambda x:(-counts[x],x))[:14]
    h=hashlib.sha256()
    with args.input.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    report=dict(schema_version=1,scope='generic-global',origin='separate BF16 calibration tensor; NOT per-head paper calibration',high_bytes=values,calibration_sha256=h.hexdigest(),tensor_key=args.tensor_key,values=len(raw)//2)
    if args.output.suffix!='.py':raise ValueError('Output must be a codebook .py file')
    with args.output.open('x',encoding='utf8') as f:
        f.write('HIGH_BYTES = '+repr(values)+'\nCALIBRATION = '+repr(report)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()
