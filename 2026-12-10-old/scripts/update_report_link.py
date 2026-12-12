"""Keep the README report link scoped to the repository publishing it."""
import argparse
import os
from pathlib import Path
import re
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
START = '<!-- report-site-link:start -->'
END = '<!-- report-site-link:end -->'


def pages_url(repository):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('Expected owner/repository')
    owner, name = repository.split('/')
    base = 'https://' + owner.lower() + '.github.io/'
    return base if name.lower() == owner.lower() + '.github.io' else base + quote(name, safe='') + '/'


def update(readme, repository):
    readme = Path(readme)
    original = readme.read_text(encoding='utf-8')
    line = '**Interactive benchmark report:** [Open online report](' + pages_url(repository) + ')'
    block = START + '\n' + line + '\n' + END
    pattern = re.escape(START) + r'.*?' + re.escape(END)
    if START in original:
        updated, count = re.subn(pattern, lambda _: block, original, count=1, flags=re.S)
        if count != 1:
            raise ValueError('Incomplete managed report link block')
    elif re.search(r'^\*\*(?:可视化benchmark报告|在线报告)：.*$', original, flags=re.M):
        updated = re.sub(r'^\*\*(?:可视化benchmark报告|在线报告)：.*$', lambda _: block,
                         original, count=1, flags=re.M)
    else:
        first, separator, rest = original.partition('\n')
        updated = first + '\n\n' + block + '\n' + separator + rest
    if updated != original:
        readme.write_text(updated, encoding='utf-8', newline='\n')
    return updated != original


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', default=os.environ.get('GITHUB_REPOSITORY'))
    parser.add_argument('--readme', type=Path, default=ROOT / ('ReadMe.md' if (ROOT / 'ReadMe.md').exists() else 'README.md'))
    args = parser.parse_args()
    if not args.repository:
        parser.error('Set --repository or GITHUB_REPOSITORY')
    changed = update(args.readme, args.repository)
    print('Updated' if changed else 'Unchanged', args.readme, pages_url(args.repository))
