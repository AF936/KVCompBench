"""Self-describing, lossless memory frames for official LC component pipelines."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import struct
from benchmark_routes import module_at

config=module_at(Path(__file__).with_name('config.py'))
COMPONENTS=config.COMPONENTS

def pipeline_ids(pipeline):
    result=tuple(COMPONENTS.index(x) if isinstance(x,str) else x for x in pipeline)
    if len(result)>4 or any(type(x) is not int or not 0<=x<len(COMPONENTS) for x in result):
        raise ValueError('Invalid LC pipeline')
    return result

def header(pipeline):
    ids=pipeline_ids(pipeline)
    return b'KLS1'+bytes([len(ids),*ids])

def parse(frame,expected_bytes):
    if expected_bytes<0 or len(frame)<13 or frame[:4]!=b'KLS1':raise ValueError('Invalid LC frame')
    count=frame[4]
    if count>4 or len(frame)<13+count:raise ValueError('Invalid LC pipeline header')
    pipeline=pipeline_ids(tuple(frame[5:5+count]));raw=frame[5+count:]
    if struct.unpack_from('<q',raw)[0]!=expected_bytes:raise ValueError('LC output size mismatch')
    chunks=(expected_bytes+16383)//16384;head=8+2*chunks
    if len(raw)<head:raise ValueError('Truncated LC chunk table')
    lengths=struct.unpack_from('<'+'H'*chunks,raw,8)
    if any(not 0<n<=min(16384,expected_bytes-i*16384) for i,n in enumerate(lengths)):
        raise ValueError('Invalid LC chunk size')
    if head+sum(lengths)!=len(raw):raise ValueError('LC frame payload length mismatch')
    return pipeline,raw

def capacity(size):return size+2*((size+16383)//16384)+24

@lru_cache(None)
def library(gpu=False):
    from codec_manager import artifact_path
    lib=c.CDLL(str(artifact_path('lc','native/lc/'+('libgpu.so' if gpu else 'libcpu.so'))))
    if gpu:
        lib.lc_encode_gpu.argtypes=[c.c_void_p,c.c_longlong,c.c_void_p,c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p]
        lib.lc_decode_gpu.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_void_p]
        lib.lc_encode_gpu.restype=lib.lc_decode_gpu.restype=c.c_int
    else:
        lib.lc_encode.argtypes=[c.c_void_p,c.c_longlong,c.c_void_p,c.c_void_p,c.c_int]
        lib.lc_decode.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.c_int]
        lib.lc_encode.restype=lib.lc_decode.restype=c.c_longlong
    return lib

def compress_pipeline(raw,pipeline):
    ids=pipeline_ids(pipeline);stages=(c.c_int*max(1,len(ids)))(*ids)
    source=c.create_string_buffer(raw);out=c.create_string_buffer(capacity(len(raw)))
    size=library().lc_encode(source,len(raw),out,stages,len(ids))
    if not 8<=size<=len(out):raise RuntimeError('LC compressed length out of bounds')
    return header(ids)+out.raw[:size]

def decompress(frame,expected_bytes,metadata):
    ids,raw=parse(frame,expected_bytes);stages=(c.c_int*max(1,len(ids)))(*ids)
    source=c.create_string_buffer(raw+b'\0'*8);out=c.create_string_buffer(max(1,expected_bytes))
    size=library().lc_decode(source,out,stages,len(ids))
    if size!=expected_bytes:raise ValueError('LC decompressed length mismatch')
    return out.raw[:size]

def compress(raw,metadata):
    # Low-level package API accepts a frozen pipeline. The benchmark Backend owns
    # calibration/search so search cannot enter measured encode API windows.
    return compress_pipeline(raw,metadata.get('lc_pipeline',('BIT_2','RLE_1')))

class GPU:
    def __init__(self,stream):
        import torch
        self.torch=torch;self.stream=stream;self.lib=library(True);self.pipelines={}
    def stages(self,pipeline):
        ids=pipeline_ids(pipeline)
        if ids not in self.pipelines:
            with self.torch.cuda.stream(self.stream):
                self.pipelines[ids]=self.torch.tensor(ids or [0],dtype=self.torch.int32,device='cuda')
        return self.pipelines[ids]
    def prepare_encode(self,raw,pipeline):
        t=self.torch;ids=pipeline_ids(pipeline)
        with t.cuda.stream(self.stream):
            src=t.frombuffer(bytearray(raw),dtype=t.uint8).to('cuda') if raw else t.empty(0,dtype=t.uint8,device='cuda')
            out=t.empty(capacity(len(raw)),dtype=t.uint8,device='cuda')
            size=t.empty(1,dtype=t.int64,device='cuda')
            carry=t.empty(max(1,(len(raw)+16383)//16384),dtype=t.int64,device='cuda')
            stages=self.stages(ids)
        return src,out,size,carry,stages,ids,len(raw)
    def encode(self,value):
        src,out,size,carry,stages,ids,n=value
        status=self.lib.lc_encode_gpu(src.data_ptr(),n,out.data_ptr(),size.data_ptr(),carry.data_ptr(),stages.data_ptr(),len(ids),self.stream.cuda_stream)
        if status:raise RuntimeError('LC GPU encode launch error '+str(status))
        return value
    def finish_encode(self,value,expected):
        src,out,size,carry,stages,ids,n=value;self.stream.synchronize()
        length=int(size.item()) if n else 8
        if not 8<=length<=out.numel():raise RuntimeError('LC GPU compressed length out of bounds')
        frame=header(ids)+out[:length].cpu().numpy().tobytes();parse(frame,expected)
        return frame
    def prepare_decode(self,frames,sizes):
        if len(frames)!=len(sizes):raise ValueError('LC frame/size count mismatch')
        t=self.torch;entries=[]
        with t.cuda.stream(self.stream):
            for frame,n in zip(frames,sizes):
                ids,raw=parse(frame,n);src=t.frombuffer(bytearray(raw+b'\0'*8),dtype=t.uint8).to('cuda')
                out=t.empty(n,dtype=t.uint8,device='cuda');size=t.empty(1,dtype=t.int64,device='cuda')
                entries.append((src,out,size,self.stages(ids),ids,n))
        def call():
            for src,out,size,stages,ids,n in entries:
                if n:
                    status=self.lib.lc_decode_gpu(src.data_ptr(),out.data_ptr(),size.data_ptr(),stages.data_ptr(),len(ids),self.stream.cuda_stream)
                    if status:raise RuntimeError('LC GPU decode launch error '+str(status))
            return [x[1] for x in entries]
        return dict(call=call,finish=lambda value:value,keep=entries)
    def validate(self,parts,prepared):
        if len(parts)!=len(prepared['keep']):raise ValueError('LC decoded frame count mismatch')
        for raw,(_,_,size,_,_,n) in zip(parts,prepared['keep']):
            if len(raw)!=n or (n and int(size.item())!=n):raise ValueError('LC GPU decoded size mismatch')

def compress_gpu(raw,metadata):
    import torch
    gpu=GPU(torch.cuda.current_stream())
    return gpu.finish_encode(gpu.encode(gpu.prepare_encode(raw,metadata.get('lc_pipeline',('BIT_2','RLE_1')))),len(raw))

def decompress_gpu(frame,expected_bytes,metadata):
    import torch
    gpu=GPU(torch.cuda.current_stream());prepared=gpu.prepare_decode([frame],[expected_bytes])
    out=prepared['call']();gpu.stream.synchronize()
    return out[0].cpu().numpy().tobytes()


def compress_fixed(raw,metadata,pipeline):
    return compress_pipeline(raw,pipeline)

def compress_gpu_fixed(raw,metadata,pipeline):
    return compress_gpu(raw,dict(metadata,lc_pipeline=pipeline))
