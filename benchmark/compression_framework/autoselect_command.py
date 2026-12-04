"""Run AutoSelection from the unified benchmark settings."""
import json,os,subprocess,sys
from pathlib import Path
from experiment_config import load_settings,auto_configuration


def run(args,root,interpreter,environment,config_path):
    settings=config_path(args.settings)
    config=load_settings(settings)
    if not config.has_section("autoselection"):config.add_section("autoselection")
    if not config.has_section("paths"):config.add_section("paths")
    for option,key in (("baseline","baseline"),("datasets","datasets"),("paths","paths"),("methods","methods"),("stage","stage"),("sample","sample_pages"),("encode_weight","encode_weight"),("gpu","cuda_visible_devices")):
        value=getattr(args,option,None)
        if value is not None:config["autoselection"][key]=str(value)
    if args.input:config["paths"]["input"]=str(args.input)
    if args.output:config["paths"]["auto_output"]=str(config_path(args.output).resolve().parent)
    values,scheduler=auto_configuration(config,root)
    baseline=Path(values["baseline"]);output=Path(values["output"]);directory=output.parent
    raw=load_settings(baseline/"settings-run.ini")
    for key in ("cpu_encode_threads","encode_batch_blocks","decode_batch_blocks","lcm_bf16","lcm_fp8","execution_device","max_batch_bytes"):
        if config.has_option("benchmark",key) and raw.has_option("benchmark",key) and config.get("benchmark",key).strip()!=raw.get("benchmark",key).strip():
            raise ValueError("Settings conflict with raw baseline: benchmark."+key)
    for section in config.sections():
        if section.startswith("dataset:") or section in ("lc_search","benchmark_gpu_backends"):
            if raw.has_section(section):
                for key,value in config[section].items():
                    if raw.has_option(section,key) and value.strip()!=raw.get(section,key).strip():
                        raise ValueError("Settings conflict with raw baseline: "+section+"."+key)
    python=interpreter(settings)
    if args.plan:
        print(json.dumps(dict(python=str(python),settings=str(settings),run=values,scheduler=scheduler),indent=2));return 0
    code=root/"benchmark/autoselection";sys.path.insert(0,str(code))
    from table_scheduler import output_lock,PARENT_LOCK
    with output_lock(output):
        directory.mkdir(parents=True,exist_ok=True)
        snapshot=directory/"settings-run.ini"
        with snapshot.open("w",encoding="utf-8") as handle:config.write(handle)
        env=environment(settings);env[PARENT_LOCK]=json.dumps(dict(pid=os.getpid(),path=str((directory/".autoselection.lock").resolve())))
        result=subprocess.run([str(python),"-B",str(code/"run_autoselect.py"),str(snapshot)],cwd=root,env=env,check=False)
        if result.returncode:raise RuntimeError("AutoSelection workers failed: "+str(result.returncode))
        subprocess.run([str(python),"-B",str(code/"report.py"),"--baseline",str(baseline),"--run-dir",str(output),"--out",str(root/"benchmark/output"),"--encode-weight",values["encode_weight"]],cwd=root,env=env,check=True)
    return 0
