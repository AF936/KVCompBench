"""Generate memory bridges around pinned official LC CPU/CUDA components."""
from pathlib import Path
import importlib.metadata as md
import json,re,subprocess,sys
from config import COMPONENTS,REVISION

source,prefix=map(Path,sys.argv[1:3]);target=prefix/'native/lc_search';target.mkdir(parents=True,exist_ok=True)
def package_file(name,suffix):
    d=md.distribution(name)
    return next(Path(d.locate_file(f)).resolve() for f in d.files if str(f).endswith(suffix))
nvcc=package_file('nvidia-cuda-nvcc','/bin/nvcc')
runtime=package_file('nvidia-cuda-runtime','/include/cuda_runtime.h').parent
cccl=package_file('nvidia-cuda-cccl','/include/cccl/cuda/atomic').parent.parent
lib=package_file('nvidia-cuda-runtime','/lib/libcudart.so.13').parent
flags=['-O3','-march=native','-fopenmp','-mno-fma','-ffp-contract=off','-fPIC']
def run(args):
    print('BUILD',*map(str,args),flush=True)
    subprocess.run(list(map(str,args)),cwd=source,check=True,timeout=600)
def replace_tag(code,tag,text):
    pattern=r'/\*##'+tag+r'-beg##\*/[\s\S]*?/\*##'+tag+r'-end##\*/'
    code,n=re.subn(pattern,lambda _:text,code)
    if n!=1:raise ValueError('Pinned LC template marker changed: '+tag)
    return code
for gpu,ext in [(False,'cpp'),(True,'cu')]:
    objects=[];kind='d' if gpu else 'h'
    for encoder,direction in [(True,'compressor'),(False,'decompressor')]:
        code=(source/f'{direction}-framework.{ext}').read_text()
        if gpu:code=code[:code.index('struct GPUTimer')]
        else:
            head=code[:code.index('struct CPUTimer')]
            begin=code.index('static void h_encode' if encoder else 'static void h_decode')
            code=head+code[begin:code.index('int main')]
        includes='\n'.join(f'#include "components/{kind}_{name}.h"' for name in COMPONENTS)
        code=replace_tag(code,'include',includes)
        args=', temp' if gpu else ''
        swap='byte* swap_tmp=in; in=out; out=swap_tmp;' if gpu else 'std::swap(in,out);'
        cases='\n'.join(f'case {i}: '+('good = ' if encoder else '')+f'{kind}_{"" if encoder else "i"}{name}(csize,in,out{args}); break;' for i,name in enumerate(COMPONENTS))
        loop=('for(int stage=0; stage<stage_count && good; ++stage)' if encoder else 'for(int stage=stage_count-1; stage>=0; --stage)')
        body=loop+' {\n'+swap+'\nswitch(stages[stage]) {\n'+cases+'\n}\n'+('__syncthreads();' if gpu else '')+'\n}'
        code=replace_tag(code,'comp-encoder' if encoder else 'comp-decoder',body)
        if gpu:
            old='long long* const __restrict__ fullcarry)' if encoder else 'long long* const __restrict__ g_outsize)'
            assert code.count(old)==1
            code=code.replace(old,old[:-1]+', const int* stages, int stage_count)')
            if encoder:
                wrapper='''extern "C" int lc_encode_gpu(const byte* in,long long n,byte* out,long long* size,long long* carry,const int* stages,int count,void* stream) {
                  cudaStream_t s=(cudaStream_t)stream;
                  if(!n){cudaMemsetAsync(out,0,8,s);cudaMemsetAsync(size,0,8,s);return 0;}
                  cudaMemsetAsync(carry,0,((n+CS-1)/CS)*8,s);
                  d_reset<<<1,1,0,s>>>();d_encode<<<256,TPB,0,s>>>(in,n,out,size,carry,stages,count);return (int)cudaGetLastError();}'''
            else:
                wrapper='''extern "C" int lc_decode_gpu(const byte* in,byte* out,long long* size,const int* stages,int count,void* stream) {
                  cudaStream_t s=(cudaStream_t)stream;d_reset<<<1,1,0,s>>>();
                  d_decode<<<256,TPB,0,s>>>(in,out,size,stages,count);return (int)cudaGetLastError();}'''
        else:
            assert code.count('long long& outsize)')==1
            code=code.replace('long long& outsize)','long long& outsize,const int* stages,int stage_count)')
            wrapper=('''extern "C" long long lc_encode(const byte* in,long long n,byte* out,const int* stages,int count) {
                      if(!n){*((long long*)out)=0;return 8;}long long size=0;h_encode(in,n,out,size,stages,count);return size;}''' if encoder else
                     '''extern "C" long long lc_decode(const byte* in,byte* out,const int* stages,int count) {
                      long long size=0;h_decode(in,out,size,stages,count);return size;}''')
        generated=target/f'{direction}.{ext}';generated.write_text(code+'\n'+wrapper)
        obj=generated.with_suffix('.o');objects.append(obj)
        if gpu:run([nvcc,'-O3','-arch=compute_80','-fmad=false','-std=c++17','-Xcompiler',','.join(flags),'-I'+str(source),'-I'+str(runtime),'-I'+str(cccl),'-c',generated,'-o',obj])
        else:run(['g++',*flags,'-std=c++17','-I'+str(source),'-c',generated,'-o',obj])
    output=target/('libgpu.so' if gpu else 'libcpu.so')
    if gpu:run([nvcc,'-shared','-Xcompiler','-fopenmp',*objects,'-L'+str(lib),'-Xlinker','-rpath='+str(lib),'-o',output])
    else:run(['g++','-shared','-fopenmp',*objects,'-o',output])
(target/'build-info.json').write_text(json.dumps(dict(revision=REVISION,components=COMPONENTS,
    chunk_bytes=16384,cpu_flags=flags,gpu_target='compute_80',gpu_fmad=False,
    nvcc=subprocess.check_output([nvcc,'--version'],text=True),
    compiler=subprocess.check_output(['g++','--version'],text=True)),indent=2)+'\n')
