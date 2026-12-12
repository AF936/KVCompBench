from pathlib import Path
base=Path(__file__).parent;s=(base/'restructure4.py').read_text();exec(s.split('\nr1=root(1)')[0]);exec(s[s.index('def table('):s.index('addtext(r3,.63,1.9')])
import json,sys,io
sys.path.insert(0,'/tmp/kv_image')
from PIL import Image,ImageDraw,ImageFont
source=base/'final12/short4/capacity/KVCache无损编码评测与调优_4页_压缩效果版.pptx'
with zipfile.ZipFile(source) as z:d={n:z.read(n) for n in z.namelist()}
rs=[root(i) for i in range(1,5)]
for r in rs:clearbody(r)
r=rs[0];update(r,'KV无损编码评测：量化后还能压缩多少，如何选择编码方案','面向分级缓存与KV搬运，统一评测完整导出数据的压缩率、编码布局和token页粒度',1)
for x,title,body in [(.67,'压缩需求','长上下文和并发增加KV容量\n分级缓存反复搬运KV数据\nFP8量化后仍存在编码冗余'),(4.83,'评测对象','10个完整KV导出源\nQwen / DeepSeek，BF16 / FP8 / FP4\n通用Codec与可逆布局变换'),(8.99,'统一方法','逐字节校验与独立进程恢复\n比较16–256 tokens完整页\n按实际码流、索引与辅助字段计费')]:
 addtext(r,x,2.02,3.73,.45,title,21,'163F72',True);addtext(r,x,2.66,3.73,1.7,body,16,fill='EDF3F8')
addtext(r,.72,4.78,11.9,.55,'评测流程：原始KV → 布局 / token页组包 → 编码归档 → 完整恢复 → 校验与统计',20,'163F72',True)
addtext(r,.72,5.67,11.9,1.1,'CPU共2520项、GPU共600项配置均已记录，其中1719项、494项成功；其余保留原始状态。\n整体比较编码器，专项测试布局与页大小；不同费用口径分别比较，不混合排名。',16)
r=rs[1];update(r,'整体结果：完整KV数据在不同精度下均有压缩空间','256-token完整源CPU存储轨道；压缩率包含scale、descriptor、索引及实际归档费用',2)
data=json.loads((base/'server_update/full_storage_snapshot.json').read_text())['full_cpu_tokens'];methods=['zstd:3','zstd:9','lz4','zlib:6','openzl','zipnn-huffman','fse','rans'];files=sorted(set(x['source_file'].split('/')[-1] for x in data if x.get('source_file')));rows=[]
for f in files:
 row=[f.replace('.pt','').replace('deepseek','DS').replace('qwen','Qwen').replace('_fp8','').replace('_fp4','')]
 for m in methods:
  x=next((x for x in data if x.get('source_file','').endswith('/'+f) and x['method']==m),None)
  row.append(f"{x['ratio']:.3f}" if x and x['status']=='complete' else {'unsupported':'N/A','timeout':'T','failed':'F'}.get(x['status'] if x else '', '—'))
 rows.append(row)
table(r,.65,2.02,12.03,['数据','Zstd-3','Zstd-9','LZ4','zlib-6','OpenZL','ZipNN','FSE','rANS'],rows,[2.83]+[1.15]*8,10.7,.35)
addtext(r,.72,6.05,11.9,.7,'FP8：Qwen E5 / Zstd-3达到1.701×，Qwen E4达到1.353×；数据格式与分布会影响最优算法。\n同一模型下也应按精度选择编码器，不能仅凭“已量化”判断剩余可压缩性。',16,'163F72',True)
addtext(r,.72,6.84,11.9,.24,'N/A：不支持；T：超时；F：失败；—：无结果。仅成功项给出压缩率。',11)
r=rs[2];update(r,'布局调优：全量Qwen数据上，通道重排提高压缩率','Zstd-3、256 tokens页；Qwen全部16个导出层，仅展示同口径下已验证的正收益组合',3)
rows=[['E4M3FN','联合K/V','通道重排','1.354×','1.368×','+1.0%'],['E4M3FN','K/V分离','通道重排','1.357×','1.384×','+2.0%'],['E5M2','联合K/V','通道重排','1.709×','1.733×','+1.4%'],['E5M2','K/V分离','通道重排','1.701×','1.732×','+1.8%']]
table(r,.67,2.05,12,['FP8格式','组包方式','优化操作','原始布局','优化后','压缩率提升'],rows,[1.7,2.1,2.1,1.9,1.9,2.3],14,.64)
addtext(r,.74,5.58,11.8,.65,'全量结果：E4最高1.384×，E5最高1.733×；在固定页大小下，通过布局调整进一步减少编码字节。',18,'BF2525',True)
addtext(r,.74,6.38,11.8,.5,'本页按FP8 payload + 每frame 40 B索引计费，与完整归档表分列；提升幅度由已报告三位小数换算。',13)
r=rs[3];update(r,'粒度调优：16–256 tokens全量对比，大页压缩率更高','Zstd-3完整导出源；含scale、descriptor、索引与码表，四组FP8数据在相同口径下比较',4)
# Draw measured capacity curves without speed data.
allrows=json.loads((base/'server_update/token_results_latest.json').read_text())['full_cpu_tokens'];tokens=[16,32,64,128,256];series=[]
for f,label,col in [('qwen_fp8_e4m3fn.pt','Qwen E4','#367CB4'),('qwen_fp8_e5m2.pt','Qwen E5','#BB2525'),('deepseek_fp8_e4m3fn.pt','DeepSeek E4','#269080'),('deepseek_fp8_e5m2.pt','DeepSeek E5','#BB7722')]:
 vals=[next(x['ratio'] for x in allrows if x.get('source_file','').endswith('/'+f) and x['method']=='zstd:3' and x['track']=='vram_access' and x['frame_tokens']==t and x['status']=='complete') for t in tokens];series.append((label,col,vals))
im=Image.new('RGB',(1450,650),'white');dr=ImageDraw.Draw(im);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';ft=ImageFont.truetype(font,23);small=ImageFont.truetype(font,20);x0,x1,y0,y1=115,1220,95,550
for val in [.9,1.1,1.3,1.5,1.7]:
 y=y1-(val-.9)/.85*(y1-y0);dr.line((x0,y,x1,y),fill='#dfe5eb',width=2);dr.text((40,y-13),f'{val:.1f}',fill='#31465a',font=ft)
for i,t in enumerate(tokens):
 x=x0+i*(x1-x0)/4;dr.text((x-20,y1+15),str(t),fill='#31465a',font=ft)
for j,(label,col,vals) in enumerate(series):
 dr.line((140+j*310,30,185+j*310,30),fill=col,width=4);dr.text((195+j*310,15),label,fill=col,font=ft)
 pts=[(x0+i*(x1-x0)/4,y1-(v-.9)/.85*(y1-y0)) for i,v in enumerate(vals)];dr.line(pts,fill=col,width=4)
 for x,y in pts:dr.ellipse((x-6,y-6,x+6,y+6),fill=col)
 x,y=pts[-1];dr.text((x+15,y-14),f'{vals[-1]:.3f}x',fill=col,font=small)
dr.line((x0,y0,x0,y1,x1,y1),fill='#31465a',width=3);dr.text((530,600),'Page size (tokens)',fill='#31465a',font=ft);dr.text((12,65),'Ratio',fill='#31465a',font=small)
img=base/'final12/short4/全量FP8粒度压缩率.png';im.save(img)
# Reuse a valid picture element and add only an image relationship.
with zipfile.ZipFile(base/'final12/KVCache无损编码评测与调优_12页_标题图例调整版.pptx') as z:rr=E.fromstring(z.read('ppt/slides/slide10.xml'))
pic=copy.deepcopy(rr.find('.//p:pic',ns));pic.find('p:nvPicPr/p:cNvPr',ns).set('id','300');pic.find('.//a:blip',ns).set(q(R,'embed'),'rIdCapacityChart');xf=pic.find('p:spPr/a:xfrm',ns);xf.find('a:off',ns).attrib.update({'x':I(.62),'y':I(1.98)});xf.find('a:ext',ns).attrib.update({'cx':I(8.35),'cy':I(3.75)});r.find('p:cSld/p:spTree',ns).append(pic)
rels='http://schemas.openxmlformats.org/package/2006/relationships';relroot=E.fromstring(d['ppt/slides/_rels/slide4.xml.rels']);E.SubElement(relroot,'{'+rels+'}Relationship',{'Id':'rIdCapacityChart','Type':R+'/image','Target':'../media/capacity_full.png'});d['ppt/slides/_rels/slide4.xml.rels']=E.tostring(relroot,encoding='UTF-8',xml_declaration=True);d['ppt/media/capacity_full.png']=img.read_bytes()
addtext(r,9.3,2.19,3.3,.52,'Qwen E5：1.701×',22,'BF2525',True)
addtext(r,9.3,2.97,3.3,2.55,'16→256 tokens\n1.229× → 1.701×\n\n四组数据均随页增大\n获得更高压缩率\n\n大页适合容量优先场景',16,fill='EDF3F8')
addtext(r,.74,6.02,11.8,.43,'容量结果已明确：结合数据格式、Codec、布局与页大小选择方案，避免只固定一种编码配置。',17,'163F72',True)
addtext(r,.74,6.67,11.8,.34,'后续调优：CPU编码与GPU解码仍需提速，重点优化编码实现、批量处理和流水重叠。',14)
for i,r in enumerate(rs,1):d[f'ppt/slides/slide{i}.xml']=E.tostring(r,encoding='UTF-8',xml_declaration=True)
out=base/'final12/short4/KVCache无损编码评测与调优_4页_全量结果版.pptx'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for n,v in d.items():z.writestr(n,v)
print(out)
