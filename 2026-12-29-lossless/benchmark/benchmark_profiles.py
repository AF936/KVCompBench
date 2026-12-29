"""List, inspect and apply versioned benchmark profiles."""
import argparse
import configparser
import json
from pathlib import Path

from benchmark_catalog import Catalog


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / 'benchmark'
PROFILE_DIR = BENCHMARK / 'profiles'
SCHEMA = 'kvcompbench.profile.v1'
DOMAINS = {'correctness', 'storage', 'serving'}
ROUTES = {'CPU-CPU', 'CPU-GPU', 'GPU-GPU'}


def load_profiles(directory=PROFILE_DIR):
    profiles = {}
    catalog = Catalog()
    for path in sorted(Path(directory).glob('*.json')):
        profile = json.loads(path.read_text(encoding='utf-8'))
        validate_profile(profile, catalog)
        if profile['id'] in profiles:
            raise ValueError('Duplicate profile: ' + profile['id'])
        profiles[profile['id']] = dict(profile, file=path.name)
    if not profiles:
        raise ValueError('No benchmark profiles found')
    return profiles


def validate_profile(profile, catalog=None):
    if profile.get('schema') != SCHEMA:
        raise ValueError('Unsupported profile schema')
    if not profile.get('id') or not profile.get('title'):
        raise ValueError('Profile requires id and title')
    if not profile.get('description'):
        raise ValueError('Profile requires description')
    if not profile.get('codecs'):
        raise ValueError('Profile requires non-empty codecs')
    if not profile.get('collections') or not profile.get('components'):
        raise ValueError('Profile requires collections and components')
    if not profile.get('routes') or not set(profile['routes']) <= ROUTES:
        raise ValueError('Profile has invalid routes')
    domains = profile.get('result_domains', [])
    if not domains or not set(domains) <= DOMAINS:
        raise ValueError('Profile has invalid result domains')
    if not isinstance(profile.get('settings_overrides'), dict):
        raise ValueError('Profile requires settings_overrides')
    if catalog is not None:
        collections = {item['id'] for item in catalog.collections()}
        components = {item['component'] for item in catalog.datasets()}
        for external in catalog.external_collections():
            components.update(item['id'] for item in external['components'])
        if not set(profile['collections']) <= collections:
            raise ValueError('Profile references unknown collections')
        if not set(profile['components']) <= components:
            raise ValueError('Profile references unknown components')


def get_profile(identifier, directory=PROFILE_DIR):
    try:
        return load_profiles(directory)[identifier]
    except KeyError:
        raise KeyError('Unknown profile: ' + identifier) from None


def apply_profile(identifier, output, base=None, directory=PROFILE_DIR):
    profile = get_profile(identifier, directory)
    if base:
        base = Path(base)
    else:
        local = BENCHMARK / 'settings.txt'
        base = local if local.is_file() else BENCHMARK / 'settings.example.txt'
    output = Path(output)
    if output.exists():
        raise FileExistsError('Output settings already exists: ' + str(output))
    config = configparser.ConfigParser(interpolation=None)
    if not config.read(base, encoding='utf-8'):
        raise FileNotFoundError('Base settings missing: ' + str(base))
    for section, values in profile['settings_overrides'].items():
        if not config.has_section(section):
            config.add_section(section)
        for key, value in values.items():
            config.set(section, key, str(value))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='\n') as handle:
        config.write(handle)
    return profile


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    show = sub.add_parser('show')
    show.add_argument('identifier')
    apply = sub.add_parser('apply')
    apply.add_argument('identifier')
    apply.add_argument('--output', type=Path, required=True)
    apply.add_argument('--base', type=Path)
    return parser


def main(argv=None):
    args = create_parser().parse_args(argv)
    if args.command == 'list':
        for profile in load_profiles().values():
            print(
                profile['id'],
                ','.join(profile['result_domains']),
                ','.join(profile['routes']),
                profile['title'],
            )
        return 0
    if args.command == 'show':
        print(json.dumps(get_profile(args.identifier), indent=2, ensure_ascii=False))
        return 0
    profile = apply_profile(args.identifier, args.output, args.base)
    print(
        json.dumps(
            {
                'profile': profile['id'],
                'output': str(args.output),
                'command_flags': profile.get('command_flags', []),
            },
            indent=2,
        )
    )
    return 0
