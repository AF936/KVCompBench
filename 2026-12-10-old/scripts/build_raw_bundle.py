"""Bundle tensor files into one byte-exact file for layout=raw_bundle."""
import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch


SCHEMA = 'kvcompbench.raw-bundle.v1'


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def record_id(path, payload, root):
    relative = path.relative_to(root).as_posix()
    if isinstance(payload, dict):
        parts = [
            payload.get('sample_id'),
            payload.get('stage'),
            None if payload.get('rank') is None else 'rank_' + str(payload['rank']).zfill(4),
            payload.get('state_name'),
            payload.get('tensor_role'),
        ]
        if all(parts):
            return ':'.join(map(str, parts))
    return relative.removesuffix('.pt')


def contains_tensor(value):
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, dict):
        return any(contains_tensor(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(contains_tensor(item) for item in value)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True,
                        help='Directory recursively containing tensor .pt files')
    parser.add_argument('--output', type=Path, required=True,
                        help='Destination single .pt bundle')
    parser.add_argument('--block-bytes', type=int, default=1024 * 1024)
    parser.add_argument('--include', action='append',
                        help='Relative glob to include; repeat for multiple patterns')
    parser.add_argument('--exclude', action='append', default=[],
                        help='Relative glob to exclude; repeat for multiple patterns')
    args = parser.parse_args()
    if args.block_bytes <= 0:
        parser.error('--block-bytes must be positive')

    root = args.input.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        parser.error('input directory does not exist')
    if output.suffix != '.pt':
        parser.error('output must end with .pt')
    if output.exists():
        parser.error('output already exists')

    include = args.include or ['**/*.pt']

    def matches(relative, patterns):
        return any(
            relative.match(pattern)
            or (pattern.startswith('**/') and relative.match(pattern[3:]))
            for pattern in patterns
        )

    sources = []
    for path in sorted(root.rglob('*.pt')):
        relative = path.relative_to(root)
        if path.resolve() == output or not matches(relative, include):
            continue
        if args.exclude and matches(relative, args.exclude):
            continue
        sources.append(path)
    if not sources:
        parser.error('input directory contains no .pt files')

    data_buffer = bytearray()
    records = []
    seen_ids = set()
    for source in sources:
        payload = torch.load(
            source, map_location='cpu', weights_only=True, mmap=True
        )
        metadata = dict(payload) if isinstance(payload, dict) else {}
        tensor = payload.get('data') if isinstance(payload, dict) else payload
        if not isinstance(tensor, torch.Tensor):
            raise ValueError('Expected tensor payload in ' + str(source))
        extra_tensors = [
            key for key, value in metadata.items()
            if key != 'data' and contains_tensor(value)
        ]
        if extra_tensors:
            raise ValueError(
                'Additional tensor fields must be represented as explicit source '
                'records: ' + ', '.join(extra_tensors)
            )
        blob = (
            tensor.detach().cpu().contiguous().view(torch.uint8)
            .reshape(-1).numpy().tobytes()
        )
        identifier = record_id(source, payload, root)
        if identifier in seen_ids:
            raise ValueError('Duplicate record id: ' + identifier)
        seen_ids.add(identifier)
        record = {
            'id': identifier,
            'offset': len(data_buffer),
            'bytes': len(blob),
            'dtype': str(tensor.dtype),
            'shape': list(tensor.shape),
            'source_file': source.relative_to(root).as_posix(),
            'source_file_sha256': sha256_file(source),
            'payload_sha256': hashlib.sha256(blob).hexdigest(),
            'metadata': {
                key: value for key, value in metadata.items() if key != 'data'
            },
        }
        records.append(record)
        data_buffer.extend(blob)
        del blob, tensor, payload, metadata

    packed = {
        'schema': SCHEMA,
        'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'block_bytes': args.block_bytes,
        'data': torch.frombuffer(data_buffer, dtype=torch.uint8),
        'records': records,
        'record_count': len(records),
        'raw_bytes': len(data_buffer),
        'record_order': 'source path order, byte-exact, no dtype conversion',
        'source_root': root.name,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    if temporary.exists():
        parser.error('temporary output already exists')
    torch.save(packed, temporary)
    os.replace(temporary, output)
    print(json.dumps({
        'output': str(output),
        'records': len(records),
        'raw_bytes': len(data_buffer),
        'block_bytes': args.block_bytes,
        'sha256': sha256_file(output),
    }, indent=2))


if __name__ == '__main__':
    main()
