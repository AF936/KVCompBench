"""Versioned dataset catalog and component resolver."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / 'benchmark'
CATALOG_PATH = BENCHMARK / 'catalog' / 'catalog.json'
CODEC_CARDS_PATH = BENCHMARK / 'catalog' / 'codec-cards.json'
SCHEMA = 'kvcompbench.catalog.v1'
CODEC_CARDS_SCHEMA = 'kvcompbench.codec-cards.v1'


class Catalog:
    def __init__(self, filename=CATALOG_PATH):
        self.filename = Path(filename).resolve()
        self.data = json.loads(self.filename.read_text(encoding='utf-8'))
        self._validate()
        self._collections = {item['id']: item for item in self.data['collections']}
        self._datasets = {item['id']: item for item in self.data['datasets']}
        self._external = {
            item['id']: item for item in self.data['external_collections']
        }
        self.codec_data = json.loads(
            CODEC_CARDS_PATH.read_text(encoding='utf-8')
        )
        self._codec_cards = {}
        if self.codec_data.get('schema') != CODEC_CARDS_SCHEMA:
            raise ValueError('Unsupported codec-card schema')
        for item in self.codec_data.get('cards', []):
            identifier = item.get('id')
            if not identifier or identifier in self._codec_cards:
                raise ValueError('Duplicate or empty codec-card id')
            self._codec_cards[identifier] = dict(item)

    def _validate(self):
        if self.data.get('schema') != SCHEMA:
            raise ValueError('Unsupported catalog schema')
        names = {}
        for key in ('collections', 'datasets', 'external_collections'):
            for item in self.data.get(key, []):
                identifier = item.get('id')
                if not identifier or identifier in names:
                    raise ValueError('Duplicate or empty catalog id: ' + str(identifier))
                names[identifier] = key
        collection_ids = {item['id'] for item in self.data['collections']}
        for item in self.data['datasets']:
            if item.get('collection') not in collection_ids:
                raise ValueError('Dataset references unknown collection: ' + item['id'])
            distribution = item.get('distribution', {})
            if distribution.get('kind') == 'managed-download':
                if not distribution.get('filename') or not distribution.get('sha256'):
                    raise ValueError('Managed dataset requires filename and sha256')
        for item in self.data['external_collections']:
            if item.get('collection') not in collection_ids:
                raise ValueError('External collection references unknown collection')
            for key in ('artifact_pattern', 'metadata_pattern', 'components'):
                if key not in item:
                    raise ValueError('External collection missing ' + key)

    def collections(self):
        return [dict(item) for item in self.data['collections']]

    def datasets(self, collection=None, component=None):
        rows = []
        for item in self.data['datasets']:
            if collection and item['collection'] != collection:
                continue
            if component and item['component'] != component:
                continue
            rows.append(dict(item))
        return rows

    def external_collections(self):
        return [dict(item) for item in self.data['external_collections']]

    def dataset(self, identifier):
        try:
            return dict(self._datasets[identifier])
        except KeyError:
            raise KeyError('Unknown dataset: ' + identifier) from None

    def collection(self, identifier):
        try:
            return dict(self._collections[identifier])
        except KeyError:
            raise KeyError('Unknown collection: ' + identifier) from None

    def describe(self, identifier):
        for table in (
            self._datasets,
            self._external,
            self._collections,
            self._codec_cards,
        ):
            if identifier in table:
                return dict(table[identifier])
        raise KeyError('Unknown catalog entity: ' + identifier)

    def external(self, identifier):
        try:
            return dict(self._external[identifier])
        except KeyError:
            raise KeyError('Unknown external collection: ' + identifier) from None

    def codec_cards(self, profile=None):
        rows = [dict(item) for item in self._codec_cards.values()]
        if profile:
            rows = [
                item for item in rows
                if profile in item.get('recommended_profiles', [])
            ]
        return rows

    def codec_card(self, identifier):
        try:
            return dict(self._codec_cards[identifier])
        except KeyError:
            raise KeyError('Unknown codec card: ' + identifier) from None

    def path(self, identifier, root=None):
        item = self.dataset(identifier)
        distribution = item['distribution']
        if distribution['kind'] != 'managed-download':
            raise ValueError('Dataset requires collection-specific resolution')
        base = Path(root).expanduser().resolve() if root else BENCHMARK / 'input'
        return base / distribution['filename']

    def verify(self, identifier, root=None):
        item = self.dataset(identifier)
        path = self.path(identifier, root)
        expected = item['distribution']
        result = {
            'dataset': identifier,
            'path': str(path),
            'exists': path.is_file(),
            'expected_bytes': expected.get('bytes'),
            'actual_bytes': path.stat().st_size if path.is_file() else None,
            'expected_sha256': expected['sha256'],
            'actual_sha256': sha256(path) if path.is_file() else None,
        }
        result['ok'] = (
            result['exists']
            and (
                result['expected_bytes'] is None
                or result['actual_bytes'] == result['expected_bytes']
            )
            and result['actual_sha256'] == result['expected_sha256']
        )
        return result

    def load(self, identifier, root=None, mmap=True):
        import torch

        path = self.path(identifier, root)
        return torch.load(
            path, map_location='cpu', weights_only=True, mmap=mmap
        )

    def resolve_external(
        self, identifier, component, sample, stage, rank, root, metadata=False
    ):
        item = self.external(identifier)
        component_rows = {
            row['id']: row for row in item['components']
        }
        if component in component_rows:
            row = component_rows[component]
        else:
            row = next(
                (row for row in item['components'] if row['state_name'] == component),
                None,
            )
        if row is None:
            raise KeyError('Unknown component: ' + component)
        if sample not in item['samples']:
            raise KeyError('Unknown sample: ' + sample)
        if stage not in item['variants']['stage']:
            raise KeyError('Unknown stage: ' + stage)
        if rank not in item['variants']['rank']:
            raise KeyError('Unknown rank: ' + str(rank))
        pattern = item['metadata_pattern' if metadata else 'artifact_pattern']
        relative = pattern.format(
            sample=sample,
            stage=stage,
            rank=rank,
            file_stem=row['file_stem'],
        )
        return Path(root).expanduser().resolve() / relative


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    listing = sub.add_parser('list')
    listing.add_argument('--collection')
    listing.add_argument('--component')
    listing.add_argument('--external', action='store_true')
    codecs = sub.add_parser('codecs')
    codecs.add_argument('--profile')
    show = sub.add_parser('show')
    show.add_argument('identifier')
    path = sub.add_parser('path')
    path.add_argument('identifier')
    path.add_argument('--root', type=Path)
    verify = sub.add_parser('verify')
    verify.add_argument('identifier')
    verify.add_argument('--root', type=Path)
    resolve = sub.add_parser('resolve')
    resolve.add_argument('identifier')
    resolve.add_argument('component')
    resolve.add_argument('--sample', required=True)
    resolve.add_argument('--stage', required=True)
    resolve.add_argument('--rank', type=int, required=True)
    resolve.add_argument('--root', type=Path, required=True)
    resolve.add_argument('--metadata', action='store_true')
    return parser


def main(argv=None):
    args = create_parser().parse_args(argv)
    catalog = Catalog()
    if args.command == 'list':
        if args.external:
            rows = catalog.external_collections()
        else:
            rows = catalog.datasets(args.collection, args.component)
        for item in rows:
            print(
                item['id'],
                item.get('collection'),
                item.get('component', ''),
                item.get('variant', ''),
            )
        return 0
    if args.command == 'codecs':
        for item in catalog.codec_cards(args.profile):
            print(
                item['id'],
                ','.join(item['routes']),
                ','.join(item['recommended_profiles']),
            )
        return 0
    if args.command == 'show':
        print(json.dumps(catalog.describe(args.identifier), indent=2, ensure_ascii=False))
        return 0
    if args.command == 'path':
        print(catalog.path(args.identifier, args.root))
        return 0
    if args.command == 'verify':
        result = catalog.verify(args.identifier, args.root)
        print(json.dumps(result, indent=2))
        return 0 if result['ok'] else 1
    print(
        catalog.resolve_external(
            args.identifier,
            args.component,
            args.sample,
            args.stage,
            args.rank,
            args.root,
            args.metadata,
        )
    )
    return 0
