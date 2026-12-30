"""Cross-check GPU reproduction kernels against an independent CPU reference."""
from pathlib import Path
import sys,random,struct,json
from types import SimpleNamespace
folder=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(root/'benchmark'),str(root/'benchmark/compression_framework')]
from benchmark_routes import module_at
from batch_decode import BatchDecoder
from codec_timing import Encoder
api=module_at(folder/'api.py');backend=module_at(folder/'benchmark_backend.py')
route=SimpleNamespace(folder=folder,dtype='bf16',mode='GPU-GPU',options={'batch_kind':'reproduction-tile-batch'})
runtime=backend.Backend(route);runtime.setup(b'\0\0');runtime.stream.synchronize()
book=api.default_book();rng=random.Random(19)
raws=[]
for n in [0,1,7,8,255,256,257,1793,2048,2049,8193]:
 for highs in [book[:7],book[8:15],bytes([book[0],book[8],255]),bytes([255])]:
  raws.append(b''.join(bytes([rng.randrange(256),highs[i%len(highs)]]) for i in range(n)))
raws.append(b''.join(struct.pack('<H',i) for i in range(65536)))
raws.extend([rng.randbytes(20000),bytes([0,book[0]])*65536])
frames=[]
for raw in raws:
 p=runtime.prepare_encode(raw);runtime.stream.synchronize();value=runtime.encode(p);runtime.stream.synchronize();frame=runtime.finish_encode(value,len(raw))
 reference=api.make_frame(raw)
 assert frame==reference,('GPU frame differs from CPU',len(raw),next((i for i,(a,b) in enumerate(zip(frame,reference)) if a!=b),None))
 assert api.restore(frame,len(raw))==raw
 frames.append(frame)
# One merged launch covers heterogeneous compressed/raw/empty/tail records.
restored,seconds,kind=BatchDecoder(runtime).submit(frames,list(map(len,raws))).finish()
assert restored==raws
# Warmed repeated encoding must retain exact framing and codebooks.
encoder=Encoder(runtime,raws[-1]);first=encoder.measure(raws[-1]);second=encoder.measure(raws[-1]);assert first[0]==second[0]
result=dict(status='pass',cases=len(raws),cpu_gpu_identical_frames=True,merged_gpu_decode=True,encode_seconds=second[1],gpu_decode_seconds=seconds,kind=kind)
print('GPU_VALIDATION',json.dumps(result),flush=True)

