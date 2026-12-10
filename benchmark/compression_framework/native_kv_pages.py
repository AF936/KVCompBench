"""Lossless component pages for native DeepSeek V4 and Qwen3 KV snapshots."""
from input_collection import dataset_id
import bisect
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def load(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def native_layouts(layouts, input_dir):
    result = {}
    for source, config in layouts.items():
        if config.get('native_kv', 'false').lower() != 'true':
            result[source] = config
            continue
        value = load(str(Path(input_dir) / source))
        cache = value['kv_cache']
        components = list(dict.fromkeys(k.split('.')[0] for k in cache)) if isinstance(cache, dict) else ['kv']
        if 'kv_scales' in value:
            components.append('shared_scales')
        sizes = json.loads(config['component_page_tokens'])
        for component in components:
            name = str(Path(source).with_suffix('')).replace('\\', '/') + '__' + component + '.pt'
            result[name] = dict(config, source_file=source, component=component,
                                page_tokens=str(sizes.get(component, sizes.get('default', 1))))
    import configparser, math
    from page_alignment import lcm_multipliers
    # Explicit multipliers are carried by each native dataset configuration.
    groups = {}
    for name, layout in result.items():
        if layout.get('component') == 'shared_scales' or layout.get('native_kv', 'false').lower() != 'true':
            continue
        kind = layout['dtype']
        multiplier = int(layout.get('_lcm_bf16' if kind == 'bf16' else '_lcm_fp8', '0'))
        if multiplier:
            probe = NativePages(Path(input_dir)/layout['source_file'], dict(layout, page_tokens='1'))
            groups.setdefault((kind, multiplier), []).append((name, probe.record_bytes))
    for (kind, multiplier), members in groups.items():
        size = multiplier*math.lcm(*(n for _,n in members))
        for name, record in members:
            result[name]['page_tokens'] = str(size//record)
    return result


class NativePages:
    def __init__(self, path, config):
        import torch
        value = load(str(Path(path)))
        cache = value['kv_cache']
        self.config = dict(config)
        self.layout = 'kv'
        self.tokens = int(config['page_tokens'])
        if self.tokens < 1:
            raise ValueError('page_tokens must be positive')
        self.component = config['component']
        self.scale = None
        self.metadata = {}
        self.quantization_origin = 'native_snapshot'
        self.page_format = 'native-kv-components-v1'
        self.planes = []
        self.ranges = []
        self.ends = []
        self.raw_only = False
        names = {torch.bfloat16: 'bf16', torch.float8_e4m3fn: 'fp8_e4m3fn', torch.float8_e5m2: 'fp8_e5m2'}
        if self.component == 'shared_scales':
            tensor = value['kv_scales']
            if tensor.dtype != torch.float32 or list(tensor.shape) != list(cache.shape[:2]):
                raise ValueError('Expected one FP32 scale per layer and K/V plane')
            self.planes = [('shared_scales', tensor, True)]
            self.dtype = 'raw_fp32_scales'
            self.route_dtype = 'bf16'
            self.raw_only = True
            self.block_bytes = tensor.numel() * tensor.element_size()
            self.ranges = [((), 0, 1)]
            self.ends = [1]
            self.shared = True
        else:
            self.shared = False
            if isinstance(cache, dict):
                self.planes = [(k, t, k.endswith('.scales')) for k, t in cache.items()
                               if k == self.component or k.startswith(self.component + '.')]
                self.qwen = False
                first = self.planes[0][1]
                offsets = value['request_row_offsets'][self.component]
                if offsets[0] != 0 or offsets[-1] != first.shape[1] or any(a > b for a, b in zip(offsets, offsets[1:])):
                    raise ValueError('Invalid request row offsets')
                for _, tensor, _ in self.planes:
                    if tensor.ndim != 3 or tensor.shape[:2] != first.shape[:2]:
                        raise ValueError('Misaligned native component planes')
                self.record_bytes = sum(t.shape[2] * t.element_size() for _, t, _ in self.planes)
                self.raw_only = len(self.planes) != 1
                self.dtype = names.get(first.dtype, 'raw') if not self.raw_only else 'mixed_native'
                for layer in range(first.shape[0]):
                    for request, (start, stop) in enumerate(zip(offsets, offsets[1:])):
                        self._range((layer, request), start, stop)
            else:
                self.qwen = True
                expected = ['layer', 'key_or_value', 'request', 'token', 'kv_head', 'head_dim']
                if value.get('axes') != expected or cache.ndim != 6:
                    raise ValueError('Unsupported Qwen tensor axes')
                self.planes = [('kv', cache, False)]
                self.record_bytes = cache.shape[1] * cache.shape[4] * cache.shape[5] * cache.element_size()
                self.dtype = names[cache.dtype]
                for layer in range(cache.shape[0]):
                    for request in range(cache.shape[2]):
                        self._range((layer, request), 0, cache.shape[3])
            self.route_dtype = 'bf16' if self.raw_only else self.dtype
            self.block_bytes = self.tokens * self.record_bytes
        if not self.shared:
            actual = names.get(self.planes[0][1].dtype)
            if config.get('dtype', actual) != actual:
                raise ValueError('Native dtype does not match configuration')
        self.tensor = self.planes[0][1]
        self.shape = list(self.tensor.shape)
        self.element_bytes = self.tensor.element_size()
        self.count = self.ends[-1]
        self.per_outer = self.count
        self.dataset_metadata = dict(source_file=config['source_file'], component=self.component,
            storage_dtype=self.dtype, page_format=self.page_format,
            quantization_origin=self.quantization_origin,
            native_planes=[dict(name=n, shape=list(t.shape), dtype=str(t.dtype), scale=s) for n,t,s in self.planes],
            request_boundaries_preserved=True, shared_scales_once=self.shared,
            source_scale_encoding=value.get('scale_encoding', {}))
        from input_metadata import metadata_snapshot
        self.dataset_metadata['input_metadata'] = metadata_snapshot(value)

    def _range(self, coordinates, start, stop):
        if stop > start:
            self.ranges.append((coordinates, start, stop))
            self.ends.append((self.ends[-1] if self.ends else 0) + (stop-start+self.tokens-1)//self.tokens)

    def __len__(self):
        return self.count

    def _location(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        group = bisect.bisect_right(self.ends, index)
        coordinates, start, stop = self.ranges[group]
        begin = start + (index-(self.ends[group-1] if group else 0))*self.tokens
        return coordinates, begin, min(stop, begin+self.tokens)

    def descriptor(self, index):
        coordinates, start, stop = self._location(index)
        if self.shared:
            scale = self.block_bytes
            data = 0
        elif self.qwen:
            data = (stop-start)*self.record_bytes
            scale = 0
        else:
            data = sum((stop-start)*t.shape[2]*t.element_size() for _,t,s in self.planes if not s)
            scale = sum((stop-start)*t.shape[2]*t.element_size() for _,t,s in self.planes if s)
        return dict(index=index, layout='kv', component=self.component, coordinates=list(coordinates),
                    token_start=start, token_stop=stop, storage_dtype=self.dtype, page_format=self.page_format,
                    data_bytes=data, scale_bytes=scale, scale_offset=data, raw_bytes=data+scale)

    def __getitem__(self, index):
        import torch
        coordinates, start, stop = self._location(index)
        parts = []
        for _, tensor, _ in sorted(self.planes, key=lambda item: item[2]):
            if self.shared:
                part = tensor
            elif self.qwen:
                part = tensor[coordinates[0], :, coordinates[1], start:stop, :, :]
            else:
                part = tensor[coordinates[0], start:stop, :]
            parts.append(part.contiguous().view(torch.uint8).numpy().tobytes())
        return b''.join(parts)

    def split_page(self, index, raw):
        descriptor = self.descriptor(index)
        if len(raw) != descriptor['raw_bytes']:
            raise ValueError('Native page byte count mismatch')
        return raw[:descriptor['scale_offset']], raw[descriptor['scale_offset']:]


def compatible_raw_routes(routes, omitted):
    byte_codecs = {'identity', 'gzip', 'zlib', 'bz2', 'lzma', 'lz4', 'snappy', 'zstd', 'fse', 'huff0'}
    nvcomp = {'nvcomp-bitcomp', 'nvcomp-cascaded', 'nvcomp-lz4', 'nvcomp-snappy', 'nvcomp-gdeflate', 'nvcomp-deflate', 'nvcomp-ans', 'nvcomp-zstd', 'nvcomp-gzip'}
    for name in list(routes):
        if name.split(':')[0] not in byte_codecs and name not in nvcomp:
            omitted[name] = 'Native mixed/shared-scale payload requires a byte-oriented codec'
            del routes[name]
    return routes
