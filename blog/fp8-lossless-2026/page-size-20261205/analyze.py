"""Plot and analyze existing page-sweep measurements without rerunning codecs."""
from pathlib import Path
import hashlib
import json
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
run = json.loads((root / 'results.json').read_text(encoding='utf-8'))
assert run.get('finished') and len(run['results']) == 56
rows = run['results']
styles = [
    ('common_qwen_fp8_e4m3fn.pt', 'Qwen E4M3FN', '#2563a6', 'o'),
    ('common_qwen_fp8_e5m2.pt', 'Qwen E5M2', '#cc651f', 's'),
    ('common_deepseek_fp8_e4m3fn.pt', 'DeepSeek E4M3FN', '#168268', '^'),
    ('common_deepseek_fp8_e5m2.pt', 'DeepSeek E5M2', '#9b4292', 'D'),
]
plt.rcParams.update({'font.size': 16, 'axes.titlesize': 19, 'axes.labelsize': 17,
                     'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 14,
                     'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False})
lookup = {(r['dataset'], r['accounting'], r['page_tokens']): r for r in rows}
for scope, title in [('payload_only', 'FP8 payload only'), ('scaled_record', 'FP8 payload + FP32 scales')]:
    fig, ax = plt.subplots(figsize=(12.5, 7.2), layout='constrained')
    for name, label, color, marker in styles:
        values = [lookup[name, scope, t]['compression_ratio'] for t in run['page_tokens']]
        ax.plot(run['page_tokens'], values, color=color, marker=marker, markersize=7, linewidth=2.6, label=label)
    ax.set_xscale('log', base=2)
    ax.set_xticks(run['page_tokens'], [str(t) for t in run['page_tokens']])
    ax.set_xlabel('Tokens per independent page')
    ax.set_ylabel('Compression ratio (original / stored bytes)')
    ax.set_title(title + '\nZstd-3 · all layers and requests · 40 bytes of index per page', pad=15)
    ax.grid(alpha=.2)
    ax.legend(loc='best', framealpha=.95)
    fig.savefig(root / (scope + '.png'), dpi=300)
    fig.savefig(root / (scope + '.svg'))
    plt.close(fig)
lines = ['# FP8 KV token-page sweep', '',
         'Measurement date: 5 December 2026. Full-input CPU Zstd-3 measurements on the published common-primary FP8 dataset.', '',
         '## Measurement contract', '',
         'Four FP8 files cover all 64 Qwen layers and all 43 DeepSeek layers. Each layer is paged within each of eight requests; no page crosses a request or layer boundary. Qwen K and V are grouped in the stored C-order layout. DeepSeek uses the shared latent once. Tail pages contain only their actual valid tokens.', '',
         'These published FP8 tensors were regenerated from BF16 captures, not captured from native FP8 serving. Compression restores the stored FP8 representation exactly; it does not reverse the original BF16-to-FP8 quantization error. The payload-only accounting omits scales and is therefore a component comparison, not a complete usable quantized cache archive.', '',
         'Pages contain 4, 8, 16, 32, 64, 128 or 256 tokens. Each page starts a new Zstd-3 frame, with one compressor thread and no learned dictionary. Every compressed page was decompressed and compared byte for byte. Source file and tensor SHA-256 values were checked against the published manifest.', '',
         '- **Payload-only:** numerator is FP8 data bytes; denominator is compressed FP8 data plus 40 bytes per frame. This matches the older figure’s stated charging convention, using new captures and full layer coverage.',
         '- **Scaled record:** numerator includes FP8 data and FP32 scale bytes; each page serializes its data followed by its scales, then compresses that combined byte string. The denominator adds the same 40 bytes per frame.', '',
         'Neither denominator includes the PT file container, global descriptors or a production archive implementation. The 40-byte index is a charged convention, not a serialized runnable index. These are not the full-archive measurements from the earlier presentation. No GPU, transfer, local-access latency or serving-throughput claim is made.', '',
         '## Results', '']
for scope, title in [('payload_only', 'Payload-only accounting'), ('scaled_record', 'Scaled-record accounting')]:
    lines += ['### ' + title, '', '| Dataset | 16 tokens | 64 tokens | 256 tokens | Additional savings, 16→256 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for name, label, _, _ in styles:
        selected = [lookup[name, scope, t] for t in [16, 64, 256]]
        gain = selected[-1]['savings_percent'] - selected[0]['savings_percent']
        lines.append('| ' + label + ' | ' + ' | '.join(f"{r['compression_ratio']:.4f}×" for r in selected) + f' | {gain:.3f} percentage points |')
    lines += ['', f'![{title}]({scope}.png)', '']
lines += ['## Interpretation', '',
          'The payload-only endpoint comparisons below separate the effect of charged index bytes from the change in compressed stream bytes. The latter includes Zstd frame headers, coding decisions and byte-context effects; it is not a pure measure of entropy improvement.', '']
for name, label, _, _ in styles:
    a, b, c = [lookup[name, 'payload_only', t] for t in [16, 64, 256]]
    lines += [f"- **{label}:** 16→256 tokens adds {c['savings_percent']-a['savings_percent']:.3f} percentage points of original-byte savings; 64→256 adds {c['savings_percent']-b['savings_percent']:.3f} points."]
lines += ['', 'The curves need not be smooth. For each dataset the largest adjacent step in this measured grid is:', '']
for name, label, _, _ in styles:
    pairs = [(lookup[name, 'payload_only', a], lookup[name, 'payload_only', b]) for a,b in zip(run['page_tokens'],run['page_tokens'][1:])]
    a,b = max(pairs, key=lambda pair: pair[1]['savings_percent']-pair[0]['savings_percent'])
    lines.append(f"- {label}: {a['page_tokens']}→{b['page_tokens']} tokens, {b['savings_percent']-a['savings_percent']:.3f} percentage points.")
lines += ['', 'Serialization changes, page boundaries, short tails and codec decisions can change where the gains appear. This experiment does not isolate the internal Zstd mechanism behind each discontinuity; no smoothed or interpolated measurements are substituted for the recorded points.']
lines += ['', '| Dataset, 16→256 tokens | Index-byte contribution | Compressed-stream contribution |',
          '| --- | ---: | ---: |']
for name, label, _, _ in styles:
    a, b = [lookup[name, 'payload_only', t] for t in [16, 256]]
    index_gain = 100*(a['index_bytes']-b['index_bytes'])/a['original_bytes']
    stream_gain = 100*(a['codec_bytes']-b['codec_bytes'])/a['original_bytes']
    assert abs(index_gain+stream_gain-(b['savings_percent']-a['savings_percent'])) < 1e-10
    lines.append(f'| {label} | {index_gain:.3f} percentage points | {stream_gain:.3f} percentage points |')
lines += ['', 'The scale-inclusive and payload-only ratios have different numerators. Their ratio difference is not by itself the cost of storing scales. For a common scale-inclusive denominator, the next table compares storing scales uncompressed alongside compressed payload against compressing the combined data-plus-scale page. Both alternatives charge the same 40 bytes per page.', '',
          '| Dataset, 256-token pages | Payload compressed + raw scales | Combined data + scales compressed | Difference |',
          '| --- | ---: | ---: | ---: |']
for name, label, _, _ in styles:
    a, b = [lookup[name, scope, 256] for scope in ['payload_only', 'scaled_record']]
    source = next(s for s in run['source_files'] if s['file'] == name)
    separate = a['stored_bytes'] + source['scale_bytes']
    lines.append(f"| {label} | {separate:,} B | {b['stored_bytes']:,} B | {separate-b['stored_bytes']:+,} B |")
lines += ['', 'A negative difference means the combined serialization is larger. This comparison changes serialization as well as scale coding and does not isolate scale entropy.', '',
          'A larger compression page is not automatically the best serving page. For one isolated token request, decoding an entire 256-token full page touches up to 16 times as many token records as a 16-token full page. This is a geometry bound, not measured latency, and does not include cache reuse or multi-page requests. Tail sizes and request boundaries matter.', '',
          'These fresh measurements replace the need to extrapolate a page-size trend from the archived captures. Their absolute ratios must not be presented as a reproduction of the older study, because the captures, Qwen shape, request handling and DeepSeek coverage differ.', '',
          '## Reproduction and evidence', '',
          'The output contains `results.json` (environment, source hashes, byte totals and all 56 measurements), `results.csv`, `run_sweep.py`, a snapshot of `kv_pages.py`, the two PNG/SVG figures and this analysis. Compression is re-run only by `run_sweep.py`; `analyze.py` only reads measurements and draws figures.', '',
          'Public input dataset: https://huggingface.co/datasets/AF936/KVCompBench-KV . This run identifies the exact local snapshot using the manifest hashes recorded in `results.json` rather than an unpinned moving dataset revision.', '',
          'Use Python with PyTorch, NumPy, zstandard and Matplotlib installed:', '',
          '```powershell',
          'python run_sweep.py --input "X:\\KVCompBench-input" --output "new-run" --pages-module "kv_pages.py"',
          'python analyze.py "new-run"',
          '```', '']
(root / 'analysis.md').write_text('\n'.join(lines), encoding='utf-8')
shutil.copyfile(Path(__file__), root / 'analyze.py')
checksums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS.json'}
(root / 'SHA256SUMS.json').write_text(json.dumps(checksums, indent=2)+'\n', encoding='utf-8')
print('\n'.join(lines[lines.index('## Results'):lines.index('## Interpretation')]))
