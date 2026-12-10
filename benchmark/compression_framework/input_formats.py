"""Safe, format-independent tensor discovery. Never infer axes from dimensions."""
from pathlib import Path
import re


ALIASES = ('data', 'kv', 'kv_cache', 'past_key_values', 'cache', 'tensor', 'tensors', 'state_dict')
AXES = {
    'l': 'layer', 'layers': 'layer', 'num_layers': 'layer',
    'kv': 'kv', 'key_or_value': 'kv', 'key_value': 'kv',
    'b': 'batch', 'batch_size': 'batch', 'request': 'batch',
    't': 'token', 's': 'token', 'seq': 'token', 'sequence': 'token', 'seq_len': 'token',
    'h': 'head', 'heads': 'head', 'kv_head': 'head', 'num_heads': 'head',
    'd': 'dim', 'head_dim': 'dim', 'head_size': 'dim',
}


def discover_inputs(directory):
    root = Path(directory).resolve()
    if not root.is_dir():
        return []
    extensions = {'.pt', '.pth', '.npy', '.npz', '.safetensors', '.bin', '.raw'}
    result = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in extensions:
            if not path.resolve().is_relative_to(root):
                raise ValueError('Discovered input escapes input directory: ' + str(path))
            result.append(path.relative_to(root).as_posix())
    return result


def axes(value):
    if isinstance(value, str):
        value = re.split(r'[,\s]+', value.strip().strip('[]'))
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ValueError('Axes must be a comma-separated string or a list of names')
    return [AXES.get(v.strip().lower(), v.strip().lower()) for v in value]


def load_input(path, config):
    """Read only data formats; arbitrary Python objects/pickle are never enabled."""
    import torch
    path = Path(path)
    fmt = config.get('input_format', 'auto').lower()
    if fmt == 'auto':
        fmt = {'.pt': 'torch', '.pth': 'torch', '.bin': 'bytes', '.raw': 'bytes',
               '.npy': 'npy', '.npz': 'npz', '.safetensors': 'safetensors'}.get(path.suffix.lower())
        if fmt is None:
            raise ValueError('Unknown input extension; set input_format = torch, npy, npz, safetensors or bytes')
    if fmt == 'torch':
        # Old torch.save serialization cannot mmap, but remains weights-only.
        try:
            return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        except RuntimeError as error:
            if 'mmap can only be used' not in str(error):
                raise
            return torch.load(path, map_location='cpu', weights_only=True)
    if fmt in ('npy', 'npz', 'bytes'):
        import numpy as np
        def tensor(array):
            if array.dtype.hasobject or array.dtype.kind not in 'biufc':
                raise ValueError('Only numeric/bool NumPy arrays are supported; object arrays are not loaded')
            if not array.dtype.isnative:
                raise ValueError('Non-native-endian NumPy input: export a native-endian array explicitly')
            return torch.from_numpy(array)
        if fmt == 'bytes':
            if path.stat().st_size == 0:
                raise ValueError('Empty byte input')
            return tensor(np.memmap(path, dtype=np.uint8, mode='c'))
        if fmt == 'npy':
            return tensor(np.load(path, mmap_mode='c', allow_pickle=False))
        with np.load(path, allow_pickle=False) as archive:
            return {name: tensor(archive[name]) for name in archive.files}
    if fmt == 'safetensors':
        try:
            from safetensors import safe_open
        except ImportError as error:
            raise ValueError('Safetensors input requires the optional safetensors package') from error
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            return {'metadata': handle.metadata() or {},
                    'tensors': {name: handle.get_tensor(name) for name in handle.keys()}}
    raise ValueError('Unsupported input_format: ' + str(fmt))


def pointer(value, key):
    """Literal root key, or JSON Pointer for nested dict/list/tuple paths."""
    if isinstance(value, dict) and key in value:
        return value[key]
    if not key.startswith('/'):
        raise ValueError('tensor_key not found; use a root key or JSON Pointer such as /past_key_values/0/1')
    for part in key[1:].split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        try:
            value = value[int(part)] if isinstance(value, (list, tuple)) else value[part]
        except (KeyError, IndexError, ValueError, TypeError) as error:
            raise ValueError('tensor_key not found: ' + key) from error
    return value


def tensor_leaves(value, prefix='', ancestors=None):
    import torch
    if isinstance(value, torch.Tensor):
        representation = tensor_representation(value)
        if representation is not None:
            for name, tensor in representation['tensors'].items():
                yield (prefix or '') + '/' + name, tensor
            return
        if value.device.type != 'cpu':
            raise ValueError('Input tensor must be on CPU')
        yield prefix or '/', value
    elif isinstance(value, (dict, tuple, list)):
        ancestors = set() if ancestors is None else ancestors
        if id(value) in ancestors:
            raise ValueError('Cyclic input container')
        ancestors = ancestors | {id(value)}
        entries = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in entries:
            part = str(key).replace('~', '~0').replace('/', '~1')
            yield from tensor_leaves(child, prefix + '/' + part, ancestors)


def tensor_representation(tensor):
    """Lossless sparse/quantized constituents; never densify or dequantize."""
    import torch
    if tensor.is_quantized:
        scheme = tensor.qscheme()
        metadata = dict(kind='quantized', shape=list(tensor.shape), dtype=str(tensor.dtype), qscheme=str(scheme))
        tensors = dict(int_repr=tensor.int_repr())
        if scheme in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            metadata.update(scale=tensor.q_scale(), zero_point=tensor.q_zero_point())
        elif scheme in (torch.per_channel_affine, torch.per_channel_symmetric, torch.per_channel_affine_float_qparams):
            metadata['axis'] = tensor.q_per_channel_axis()
            tensors.update(scales=tensor.q_per_channel_scales(), zero_points=tensor.q_per_channel_zero_points())
        else:
            raise ValueError('Unsupported quantization scheme: ' + str(scheme))
        return dict(metadata=metadata, tensors=tensors)
    if tensor.layout != torch.strided:
        metadata = dict(kind='sparse', shape=list(tensor.shape), dtype=str(tensor.dtype), layout=str(tensor.layout))
        if tensor.layout == torch.sparse_coo:
            metadata['is_coalesced'] = tensor.is_coalesced()
            tensors = dict(indices=tensor._indices(), values=tensor._values())
        elif tensor.layout in (torch.sparse_csr, torch.sparse_bsr):
            tensors = dict(crow_indices=tensor.crow_indices(), col_indices=tensor.col_indices(), values=tensor.values())
        elif tensor.layout in (torch.sparse_csc, torch.sparse_bsc):
            tensors = dict(ccol_indices=tensor.ccol_indices(), row_indices=tensor.row_indices(), values=tensor.values())
        else:
            raise ValueError('Unsupported tensor storage layout: ' + str(tensor.layout))
        return dict(metadata=metadata, tensors=tensors)
    return None


def representation_metadata(value, prefix=''):
    import torch
    if isinstance(value, torch.Tensor):
        result = tensor_representation(value)
        return [dict(path=prefix or '/', **result['metadata'])] if result else []
    result = []
    if isinstance(value, (dict, list, tuple)):
        for key, child in (value.items() if isinstance(value, dict) else enumerate(value)):
            result.extend(representation_metadata(child, prefix + '/' + str(key).replace('~','~0').replace('/','~1')))
    return result


def select_payload(value, config):
    import torch
    key = config.get('tensor_key', '').strip()
    if isinstance(value, torch.Tensor):
        if key not in ('', '/'):
            raise ValueError('Root input is a tensor; tensor_key must be empty or /')
        return value, '/'
    if key:
        return pointer(value, key), key
    if isinstance(value, dict):
        choices = [k for k in ALIASES if k in value and
                   (isinstance(value[k], torch.Tensor) or isinstance(value[k], (dict, list, tuple)) and
                    any(tensor_leaves(value[k])))]
        if len(choices) > 1:
            raise ValueError('Ambiguous input payloads: ' + ', '.join(choices) +
                             '; set tensor_key explicitly, or layout = tensor_tree to measure every tensor')
        if choices:
            # Unknown tensor siblings can be additional states, not metadata.
            auxiliary = {'scale', 'quantization', 'metadata', 'provenance', 'layer_indices', 'request_row_offsets'}
            if any(k != choices[0] and k not in auxiliary and any(tensor_leaves(v)) for k, v in value.items()):
                return value, '/'
            return value[choices[0]], choices[0]
    # Legacy Hugging Face ((K,V),...) and exported key_cache/value_cache,
    # heterogeneous linear states, arbitrary nested tensor dictionaries.
    return value, '/'


def resolve_tensor(value, config):
    """Return tensor and a copy of the resolved semantic config, or None for a tree."""
    import torch
    payload, key = select_payload(value, config)
    if not isinstance(payload, torch.Tensor):
        return None, dict(config, tensor_key=key)
    resolved = dict(config, tensor_key=key)
    if resolved.get('layout', 'auto') == 'auto':
        hint = config.get('axes')
        if not hint and isinstance(value, dict):
            hint = value.get('axes', value.get('layout'))
            if hint is not None:
                try:
                    candidate = axes(hint)
                    hint = candidate if 'layer' in candidate and 'token' in candidate else None
                except ValueError:
                    hint = None
        resolved['layout'] = 'kv' if hint else 'flat'
        if hint:
            resolved['axes'] = ','.join(axes(hint))
    elif resolved['layout'] == 'kv':
        hint = config.get('axes') or (value.get('axes', value.get('layout')) if isinstance(value, dict) else None)
        if not hint:
            raise ValueError('KV axes are unknown; set axes explicitly, or use layout = flat/tensor_tree for raw bytes')
        resolved['axes'] = ','.join(axes(hint))
    if resolved['layout'] == 'kv':
        names = axes(resolved['axes'])
        if len(names) != payload.ndim:
            raise ValueError('Axes count does not match input tensor rank')
        if 'kv' in names and payload.shape[names.index('kv')] != 2:
            raise ValueError('The kv axis must have size 2')
        resolved.setdefault('page_tokens', '32')
    return payload, resolved
