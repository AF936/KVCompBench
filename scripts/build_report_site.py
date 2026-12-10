"""Build a static, browser-local result viewer without publishing measurements."""
import argparse
from pathlib import Path
import shutil
ROOT = Path(__file__).resolve().parents[1]
def build(output):
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Site output must be empty: '+str(output))
    shutil.copytree(ROOT/'viewer',output,dirs_exist_ok=True)
    (output/'.nojekyll').touch()
    print('Built private result viewer:',output)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'_site')
    build(p.parse_args().output)
