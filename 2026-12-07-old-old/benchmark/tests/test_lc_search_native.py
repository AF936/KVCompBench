"""Native LC component interoperability and tail-page regression checks."""
import argparse,json,random,sys,time
from pathlib import Path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'benchmark/compression_framework'))
    from benchmark_routes import module_at
    folder=root/'benchmark/compressors/lc_search';api=module_at(folder/'api.py');search=module_at(folder/'search.py')
    settings=dict(api.config.DEFAULTS,max_candidates=512)
    plans,total=search.candidates(settings,api.config.COMPONENTS,api.config.TRANSFORMS,api.config.TERMINALS)
    rng=random.Random(20261201);checks=0;started=time.monotonic()
    cases=[]
    for n in [0,1,2,7,31,32,16383,16384,16385,90816]:
        cases.extend([bytes(n),rng.randbytes(n),(bytes(range(256))*((n+255)//256))[:n]])
    gpu=None
    if args.gpu:
        import torch
        gpu=api.GPU(torch.cuda.Stream())
    for ids in plans:
        for raw in cases:
            frame=api.compress_pipeline(raw,ids)
            assert api.decompress(frame,len(raw),{})==raw,(ids,len(raw))
            checks+=1
            if gpu:
                encoded=gpu.finish_encode(gpu.encode(gpu.prepare_encode(raw,ids)),len(raw))
                assert api.decompress(encoded,len(raw),{})==raw
                prepared=gpu.prepare_decode([frame,encoded],[len(raw)]*2)
                out=prepared['call']();gpu.stream.synchronize()
                assert [x.cpu().numpy().tobytes() for x in out]==[raw,raw]
                checks+=3
    print('NATIVE_LC_VALIDATED',json.dumps(dict(checks=checks,gpu=args.gpu,pipelines=len(plans),grammar_size=total,seconds=time.monotonic()-started)))


if __name__ == "__main__":
    main()
