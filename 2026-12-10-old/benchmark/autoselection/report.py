"""Offline interactive AutoSelection report."""
import argparse
import csv
import html
import json
from pathlib import Path
import shutil
from preprocessing_configs import CONFIGS


_ERROR_RULES = (
    ("Page geometry differs", "数据页几何与基线不一致，无法对齐比较"),
    ("NoneType", "内部接口不兼容"),
    ("not callable", "内部接口不兼容"),
    ("not supported", "该组合不受支持"),
    ("unsupported", "该组合不受支持"),
    ("No module named", "运行依赖缺失"),
    ("out of memory", "显存不足"),
    ("CUDA", "GPU 运行环境异常"),
    ("timed out", "测量超时"),
)


def friendly_error(raw):
    """Map raw exception text to a short reader-facing reason."""
    text = str(raw or "测量失败").strip()
    for key, label in _ERROR_RULES:
        if key in text:
            return label
    return text if len(text) <= 60 else "测量失败"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=Path("run"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "output")
    parser.add_argument("--encode-weight", type=float, default=.5)
    args = parser.parse_args()
    if not 0 <= args.encode_weight <= 1:
        parser.error("Invalid encode weight")
    def rate(enc, dec):
        return 1 / (args.encode_weight / enc + (1-args.encode_weight) / dec)
    from cell_identity import check_report
    check_report(args.run_dir.resolve(), args.baseline.resolve())
    native = {}
    with (args.baseline/"result.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["validation_only"]=="False" and row["blocks"]==row["verified_blocks"]:
                native[row["dataset"],row["execution_path"],row["codec"]]=row
    groups = []
    measurements = []
    for file in sorted(args.run_dir.glob("*/*/table.json")):
        route,dataset=file.parent.parent.name,file.parent.name
        table=json.loads(file.read_text(encoding="utf-8"))
        measurements.extend(dict(m, dataset=dataset, route=route) for m in table["measurements"])
        points=[]
        for (ds,path,codec),row in native.items():
            if (ds,path)!=(dataset,route):continue
            enc,dec=float(row["encode_mib_s"]),float(row["decode_mib_s"])
            points.append(dict(codec=codec,config="native",scope="full",cr=float(row["compression_ratio"]),tp=rate(enc,dec),enc=enc,dec=dec))
        for m in table["measurements"]:
            base=native.get((dataset,route,m["codec"]))
            if not m.get("verify") or base is None:continue
            enc,dec=m["enc"],m["dec"]
            points.append(dict(codec=m["codec"],config=m["config"],scope=m["scope"],cr=m["cr"],tp=rate(enc,dec),enc=enc,dec=dec,
                               gain=m["cr"]/float(base["compression_ratio"])))
        experiment=file.parent/'experiment.json'
        base=json.loads(experiment.read_text(encoding="utf-8")).get("base",[]) if experiment.exists() else []
        groups.append(dict(dataset=dataset,route=route,points=points,base=base,
                           failures=[dict(codec=m["codec"],config=m["config"],scope=m["scope"],error=friendly_error(m.get("error","测量失败"))) for m in table["measurements"] if not m.get("verify")],
                           omissions={k: friendly_error(v) for k, v in table.get("omissions", {}).items()}))
    measured = {(g["dataset"], g["route"]) for g in groups}
    for dataset, route in sorted({(ds, route) for ds, route, codec in native} - measured):
        points = []
        for (ds, path, codec), row in native.items():
            if (ds, path) != (dataset, route):
                continue
            enc, dec = float(row["encode_mib_s"]), float(row["decode_mib_s"])
            points.append(dict(codec=codec, config="native", scope="full",
                               cr=float(row["compression_ratio"]), tp=rate(enc, dec),
                               enc=enc, dec=dec))
        groups.append(dict(dataset=dataset, route=route, points=points))
    for group in groups:
        for point in group["points"]:
            for key in ("tp", "enc", "dec"):
                point[key] *= 1048576 / 1e9
    args.out.mkdir(parents=True,exist_ok=True)
    library=Path(__file__).with_name("plotly.min.js")
    library_source = library.read_text(encoding="utf-8")
    payload=json.dumps(dict(groups=groups,configs=list(CONFIGS),details={}),ensure_ascii=False).replace("<","\\u003c")
    document=Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    filename = "index.html"
    (args.out/filename).write_text(document.replace('<script src="plotly.min.js"></script>', "<script>" + library_source + "</script>").replace("__REPORT_DATA__",payload),encoding="utf-8")
    print("WROTE",args.out/filename,"groups",len(groups))


if __name__=="__main__":
    main()
