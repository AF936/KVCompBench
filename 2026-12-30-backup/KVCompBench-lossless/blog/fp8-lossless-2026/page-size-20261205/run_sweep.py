"""Full-input Zstd-3 token-page sweep with explicit 40-byte/frame accounting."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--pages-module', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print('IMPORTING_DEPENDENCIES', flush=True)
    import torch
    import zstandard as zstd
    import numpy as np
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.pages_module.parent))
    from kv_pages import Pages
    manifest_path = args.input / 'common_primary_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    expected = {r['file']: r for r in manifest['outputs']}
    run = dict(started=datetime.now(timezone.utc).isoformat(), python=sys.version,
               platform=platform.platform(), processor=platform.processor(),
               torch=torch.__version__, zstandard=zstd.__version__, numpy=np.__version__,
               codec='Zstd-3', zstd_library_version=list(zstd.ZSTD_VERSION),
               compressor=dict(level=3, threads=0, write_checksum=False, write_content_size=True),
               page_tokens=[4, 8, 16, 32, 64, 128, 256], index_bytes_per_frame=40,
               scope='All FP8 layers and requests; independent C-order pages; Qwen K/V grouped; request boundaries preserved; unpadded tails.',
               accounting={'payload_only': 'FP8 data / (Zstd(FP8 data) + 40 bytes per frame); scales excluded.',
                           'scaled_record': '(FP8 data + FP32 scales) / (Zstd(data followed by scales per page) + 40 bytes per frame).'},
               exclusions=['PT container', 'file/global descriptors', 'production allocator overhead', 'GPU/transfer/serving timing'],
               index_note='40-byte index is an accounting convention; no runnable archive/index container is serialized.',
               source_files=[], results=[])
    cctx = zstd.ZstdCompressor(level=3, threads=0, write_checksum=False, write_content_size=True)
    dctx = zstd.ZstdDecompressor()
    def save():
        (args.output / 'results.json').write_text(json.dumps(run, indent=2) + '\n', encoding='utf-8')
        if run['results']:
            with (args.output / 'results.csv').open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(run['results'][0])); w.writeheader(); w.writerows(run['results'])
    for name, info in expected.items():
        if 'fp8' not in name:
            continue
        path = args.input / name
        print('VERIFY_FILE', name, flush=True)
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8*1024*1024), b''):
                digest.update(block)
        assert digest.hexdigest() == info['sha256'], 'Source file hash mismatch: ' + name
        obj = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        axes = obj['shape_semantics']
        source = dict(file=name, sha256=digest.hexdigest(), shape=list(obj['data'].shape),
                      axes=axes, request_row_offsets=obj.get('request_row_offsets'),
                      fp8_payload_bytes=obj['data'].numel(), scale_bytes=obj['scale'].numel()*4,
                      tensor_sha256={})
        for key in ['data', 'scale']:
            sha = hashlib.sha256(obj[key].contiguous().view(torch.uint8).numpy()).hexdigest()
            assert sha == info['tensor_sha256'][key], (name, key, 'tensor hash mismatch')
            source['tensor_sha256'][key] = sha
        run['source_files'].append(source); save()
        for tokens in run['page_tokens']:
            cfg = dict(layout='kv', axes=','.join(axes), page_tokens=str(tokens),
                       kv_semantics='shared' if name.startswith('common_deepseek') else 'separate')
            pages = Pages(path, cfg)
            sizes = dict(payload_only=0, scaled_record=0)
            original = dict(payload_only=0, scaled_record=0)
            tails = 0
            started = time.perf_counter()
            for i in range(len(pages)):
                desc = pages.descriptor(i)
                raw = pages[i]
                payload, scales = pages.split_page(i, raw)
                assert len(scales) == desc['scale_bytes']
                tails += int(desc['token_stop']-desc['token_start'] < tokens)
                for scope, value in [('payload_only', payload), ('scaled_record', raw)]:
                    encoded = cctx.compress(value)
                    assert dctx.decompress(encoded) == value, (name, tokens, i, scope)
                    sizes[scope] += len(encoded)
                    original[scope] += len(value)
                if i and i % 20000 == 0:
                    print('PROGRESS', name, tokens, i, '/', len(pages), flush=True)
            assert original['payload_only'] == source['fp8_payload_bytes']
            assert original['scaled_record'] == source['fp8_payload_bytes'] + source['scale_bytes']
            for scope in sizes:
                stored = sizes[scope] + 40*len(pages)
                run['results'].append(dict(dataset=name, page_tokens=tokens, accounting=scope,
                    frames=len(pages), tail_frames=tails, original_bytes=original[scope],
                    codec_bytes=sizes[scope], index_bytes=40*len(pages), stored_bytes=stored,
                    compression_ratio=original[scope]/stored,
                    savings_percent=100*(1-stored/original[scope]), verified_frames=len(pages),
                    all_pages_byte_exact=True))
            save()
            print('COMPLETE', name, tokens, 'frames', len(pages),
                  'payload_ratio', round(original['payload_only']/(sizes['payload_only']+40*len(pages)), 6),
                  'scaled_ratio', round(original['scaled_record']/(sizes['scaled_record']+40*len(pages)), 6),
                  'wall_seconds', round(time.perf_counter()-started, 2), flush=True)
        del obj, pages
    run['finished'] = datetime.now(timezone.utc).isoformat()
    assert len(run['results']) == 56
    save()
    shutil.copyfile(args.pages_module, args.output / 'kv_pages.py')
    shutil.copyfile(Path(__file__), args.output / 'run_sweep.py')
    print('SWEEP_FINISHED', flush=True)


if __name__ == '__main__':
    main()
