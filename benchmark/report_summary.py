"""Component elapsed times and coverage-checked source-level report summaries."""
import collections
import configparser
import math
from pathlib import Path


RATES = ('encode_mib_s', 'decode_mib_s', 'encode_page_mib_s', 'decode_page_mib_s')


def elapsed(row, rate):
    value = row.get(rate)
    if value in (None, ''):
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('Invalid throughput for elapsed time: ' + rate)
    return float(row['raw_bytes']) / (value * 1048576)


def annotate_and_aggregate(rows, inventory, settings=None):
    mapping = {Path(x['dataset']).stem: x for x in inventory}
    if len(mapping) != len(inventory):
        raise ValueError('Duplicate component inventory entries')
    formats = {}
    if settings is not None and Path(settings).is_file():
        config = configparser.ConfigParser(interpolation=None)
        config.read(settings, encoding='utf8')
        for section in config.sections():
            if section.startswith('dataset:'):
                formats[section[8:]] = config.get(section, 'dtype', fallback='bf16')
    expected = collections.defaultdict(set)
    for dataset, item in mapping.items():
        expected[Path(item['source']).stem].add(dataset)
    grouped = collections.defaultdict(list)
    seen = set()
    for row in rows:
        item = mapping.get(row['dataset'])
        source = Path(item['source']).stem if item else row['dataset']
        if mapping and item is None:
            raise ValueError('Result component absent from inventory: ' + row['dataset'])
        if item is None:
            expected[source].add(row['dataset'])
        source_format = formats.get(item['source'], row.get('storage_dtype', 'bf16')) if item else row.get('storage_dtype', 'bf16')
        row.update(scope='component', source_dataset=source, source_dtype=source_format,
                   actual_mean_page_bytes=float(row['raw_bytes']) / float(row['blocks']))
        for rate in RATES:
            seconds = elapsed(row, rate)
            row[rate.replace('_mib_s', '_time_us')] = seconds * 1e6 if seconds is not None else None
        key = (source, row['codec'], row['execution_path'])
        unique = (*key, row['dataset'])
        if unique in seen:
            raise ValueError('Duplicate measured component: ' + str(unique))
        seen.add(unique)
        grouped[key].append(row)
    summaries = []
    for (source, codec, path), parts in grouped.items():
        if len({p.get('timing_version') for p in parts}) != 1:
            raise ValueError('Cannot combine different timing protocols')
        present = {p['dataset'] for p in parts}
        missing = sorted(expected[source] - present)
        raw = sum(float(p['raw_bytes']) for p in parts)
        compressed = sum(float(p['compressed_bytes']) for p in parts)
        blocks = sum(float(p['blocks']) for p in parts)
        verified = sum(float(p['verified_blocks']) for p in parts)
        sampled = any(str(p.get('validation_only', '')).lower() == 'true' for p in parts)
        complete = not missing and blocks == verified and not sampled
        row = dict(dataset=source, source_dataset=source, source_dtype=parts[0]['source_dtype'],
                   storage_dtype=parts[0]['source_dtype'], codec=codec, execution_path=path,
                   scope='source', coverage_complete=complete, components_measured=len(present),
                   components_expected=len(expected[source]), missing_components=missing,
                   coverage_note='小样本验证，不能作为整份 KV 的全量统计' if sampled else '',
                   raw_bytes=raw, compressed_bytes=compressed, blocks=blocks, verified_blocks=verified,
                   compression_ratio=raw/compressed if complete and compressed else None,
                   block_bytes=None, actual_mean_page_bytes=raw/blocks,
                   codec_note=parts[0].get('codec_note', ''),
                   timing_note='各组件分别测量，累计耗时相加。整份吞吐 = 总原始字节数 / 总耗时；不含未计时的跨组件调度，不能当作整份 KV 的端到端实测延迟。')
        for rate in RATES:
            times = [elapsed(p, rate) for p in parts]
            seconds = sum(times) if complete and all(t is not None for t in times) else None
            row[rate] = raw/(seconds*1048576) if seconds else None
            row[rate.replace('_mib_s', '_time_us')] = seconds*1e6 if seconds is not None else None
        calibrated=[p for p in parts if p.get('lc_pipeline')]
        if calibrated:
            row.update(lc_pipeline=' | '.join(sorted({p['lc_pipeline'] for p in calibrated})),
                       lc_mode='fixed' if all(p.get('lc_mode')=='fixed' for p in calibrated) else 'search',
                       lc_search_seconds=sum(float(p.get('lc_search_seconds') or 0) for p in calibrated),
                       lc_calibration_pages=sum(int(p.get('lc_calibration_pages') or 0) for p in calibrated))
            row['timing_note']+=(' LC 使用固定流水线，无搜索和校准页排除。' if row['lc_mode']=='fixed' else ' LC 统计仅覆盖排除校准页后的测量页面，搜索耗时另列。')
        summaries.append(row)
    return summaries
