"""Budgeted component search and a deterministic normalized Pareto-knee rule."""
import itertools,math,random

def candidates(config,components,transforms,terminals):
    index={name:i for i,name in enumerate(components)}
    def ids(names):return tuple(index[n] for n in names)
    mandatory=[(),ids(('RLE_1',)),ids(('RRE_1',)),ids(('CLOG_1',))]
    for names in [('BIT_2','RLE_1'),('BIT_4','RLE_1'),('TUPL4_1','RRE_1','CLOG_1')]:
        if len(names)<=config['max_stages']:mandatory.append(ids(names))
    universe=set()
    for n in range(config['max_stages']):
        for prefix in itertools.product(transforms,repeat=n):
            if any(a==b for a,b in zip(prefix,prefix[1:])):continue
            for last in terminals:universe.add(ids((*prefix,last)))
    universe.update(mandatory)
    other=sorted(universe-set(mandatory));random.Random(config['seed']).shuffle(other)
    result=(mandatory+other)[:config['max_candidates']]
    return result,len(universe)

def pareto(rows):
    valid=[r for r in rows if all(math.isfinite(r[k]) and r[k]>0 for k in ('cr','throughput_gb_s'))]
    if len(valid)!=len(rows):raise ValueError('Nonpositive or nonfinite LC search measurement')
    result=[]
    for row in rows:
        if not any((other['cr']>=row['cr'] and other['throughput_gb_s']>=row['throughput_gb_s'])
                   and (other['cr']>row['cr'] or other['throughput_gb_s']>row['throughput_gb_s']) for other in rows):
            result.append(row)
    # Equal coordinates use a shorter, then lexicographically smaller pipeline.
    unique={}
    for row in sorted(result,key=lambda r:(len(r['pipeline']),tuple(r['pipeline']))):
        unique.setdefault((row['cr'],row['throughput_gb_s']),row)
    return sorted(unique.values(),key=lambda r:(r['cr'],-r['throughput_gb_s'],tuple(r['pipeline'])))

def knee(rows):
    front=pareto(rows)
    if not front:raise ValueError('LC search has no valid candidates')
    if len(front)==1:return front[0],front
    lowx=min(r['cr'] for r in front);highx=max(r['cr'] for r in front)
    lowy=min(r['throughput_gb_s'] for r in front);highy=max(r['throughput_gb_s'] for r in front)
    def score(row):
        x=(row['cr']-lowx)/(highx-lowx) if highx>lowx else 1
        y=(row['throughput_gb_s']-lowy)/(highy-lowy) if highy>lowy else 1
        # Maximum signed distance above the chord between the two extremes.
        return (x+y-1,-math.hypot(1-x,1-y),-len(row['pipeline']),tuple(-i for i in row['pipeline']))
    return max(front,key=score),front

class HeldoutPages:
    def __init__(self,pages,indices):
        self._pages=pages;self.indices=tuple(indices)
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        if isinstance(index,slice):return [self._pages[i] for i in self.indices[index]]
        return self._pages[self.indices[index]]
    def __getattr__(self,name):return getattr(self._pages,name)
    def descriptor(self,index):
        source_index=self.indices[index]
        return dict(self._pages.descriptor(source_index),lc_measurement_source_index=source_index)

def split_pages(pages,requested):
    count=len(pages)
    if count<2:raise ValueError('LC search needs at least two pages for disjoint calibration and measurement')
    number=min(requested,max(1,count//10),count-1)
    calibration=sorted({i*(count-1)//max(1,number-1) for i in range(number)})
    held=set(calibration)
    return calibration,HeldoutPages(pages,[i for i in range(count) if i not in held])
