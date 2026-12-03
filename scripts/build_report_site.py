"""Build a static report site without databases, environments or input tensors."""
import argparse
from pathlib import Path
import shutil
import html

ROOT = Path(__file__).resolve().parents[1]

def build(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for source, destination in [(ROOT/'benchmark/output/raw/full', output/'raw'),
                                (ROOT/'benchmark/output/auto/bf16/report', output/'auto'),
                                (ROOT/'history', output/'history'), (ROOT/'docs', output/'about')]:
        for path in source.rglob('*'):
            if path.is_file() and path.suffix.lower() in {'.html','.csv','.png','.css','.js','.svg'} and not {'workers','run'} & set(path.relative_to(source).parts):
                target=destination/path.relative_to(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path,target)
    report=(output/'auto/index.html').read_text(encoding='utf-8')
    navigation='<nav style="padding:12px 24px;background:#fff;border-bottom:1px solid #dce5ee;font:15px system-ui;display:flex;gap:24px;flex-wrap:wrap"><strong>KVCompBench</strong><a href="raw/heatmap.html">原生 Benchmark</a><a href="history.html">历史结果</a><a href="about/index.html">项目介绍</a><a href="https://github.com/AF936/KVCompBench/tree/KVCompBench-lossless">源码与下载</a></nav>'
    import re
    report=re.sub(r'(<body\b[^>]*>)',lambda m:m.group(1)+navigation,report,count=1,flags=re.I)
    if navigation not in report:
        report=report.replace('</style>', '</style>'+navigation, 1)
    (output/'index.html').write_text(report,encoding='utf-8')
    links=[]
    for p in sorted((output/'history').rglob('*.html')):
        name=p.relative_to(output).as_posix()
        links.append('<li><a href="'+html.escape(name,quote=True)+'">'+html.escape(p.relative_to(output/'history').as_posix())+'</a></li>')
    (output/'history.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>历史结果 · KVCompBench</title><body style="max-width:1000px;margin:40px auto;padding:20px;font:16px system-ui;line-height:1.8"><a href="index.html">返回当前报告</a><h1>历史结果</h1><ul>'+''.join(links)+'</ul></body></html>',encoding='utf-8')
    (output/'.nojekyll').touch()
    print('Built',output,'with',len(links),'historical reports')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'_site')
    build(parser.parse_args().output)
