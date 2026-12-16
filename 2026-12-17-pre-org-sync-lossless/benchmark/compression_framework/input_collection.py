"""Portable input collection identity and README snapshots."""
import hashlib
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote


def relative_input(filename):
    name = str(filename).replace('\\', '/')
    path = PurePosixPath(name)
    if path.is_absolute() or ':' in name or '..' in path.parts or not path.name:
        raise ValueError('Input must be a relative path within input: ' + name)
    return path


def dataset_id(filename):
    path = relative_input(filename)
    if (path.suffix.lower() in {'.pth', '.npy', '.npz', '.safetensors', '.bin', '.raw'}
            or (path.suffix.lower() == '.pt' and path.suffix != '.pt')
            or str(path.with_suffix('')).startswith('~file~')):
        return '~file~' + quote(str(path), safe='_-.' )
    return quote(str(path.with_suffix('') if path.suffix == '.pt' else path), safe='_-.' )


def collection_snapshot(input_dir, filename):
    root = Path(input_dir).resolve()
    relative = relative_input(filename)
    source = (root / str(relative)).resolve()
    if not source.is_relative_to(root):
        raise ValueError('Input resolves outside input directory')
    folder = relative.parts[0] if len(relative.parts) > 1 else ''
    directory = root / folder if folder else root
    readme = directory / 'README.md'
    result = dict(name=folder or 'input', directory=folder, file=str(relative), readme=None)
    if readme.is_file():
        if not readme.resolve().is_relative_to(directory.resolve()):
            raise ValueError('README resolves outside its collection')
        content = readme.read_bytes()
        result['readme'] = dict(path=str(readme.relative_to(root)).replace('\\', '/'),
                                text=content.decode('utf-8-sig'), sha256=hashlib.sha256(content).hexdigest(),
                                source='input README; author-provided collection description')
    return result


def dataset_filename(identifier):
    if identifier.startswith('~file~'):
        return str(relative_input(unquote(identifier[6:])))
    return str(relative_input(unquote(identifier) + ".pt"))
