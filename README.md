# KVCompBench

<!-- report-site-link:start -->
**Interactive benchmark report:** [Open online report](https://af936.github.io/KVCompBench/)
<!-- report-site-link:end -->


用自己的 KV cache 数据评测无损压缩，在浏览器中查看自己的结果。

## 安装与运行

```bash
git clone https://github.com/AF936/KVCompBench.git
cd KVCompBench
python3 kvbench.py setup --codecs identity,gzip,zlib,bz2,lzma
```

将输入放入 `benchmark/input/`。复制 `benchmark/settings.example.txt` 为 `benchmark/settings.txt`，配置真实文件名、块大小、dtype 和布局。默认模板没有任何预选数据。参见 [自有数据配置](benchmark/DATASETS.md)。

```bash
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only --validate-only
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only
```

GPU codec 需要对应 CUDA 环境及可选 codec 安装，参见 [安装说明](benchmark/compression_framework/INSTALLATION.md)。

统一使用 `benchmark`：`--mode raw` 仅测量原生 codec；`--mode preprocessing` 自动完成原生测量，再进行预处理选择与测量。可在 `[benchmark]` 中设置 `mode`，命令行优先。预处理参数位于 `[preprocessing]`，资源配置统一位于 `[scheduler]`。Raw bundle 仅使用 raw 模式。

```bash
python3 kvbench.py benchmark --mode preprocessing --settings benchmark/settings.txt
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --plan
```

`--output benchmark/output/my-run` 指定一个完整实验目录；默认 `benchmark/output/latest`。目录包含统一的 `results.json`、可离线打开的 `index.html`、`native/` 内部测量及可选的 `preprocessing/` 搜索状态。两种模式都生成相同 schema 的结果文件。重复运行时原生测量按 fingerprint 续跑；预处理用 `round_mode = resume` 续跑已有轮次，首次运行用 `new`。

旧的 `run`、`autoselect`、`cli` 入口已移除。

## 查看自己的结果

网站默认展示 `show/` 中已选定的实验，可切换查看；“查看自己的结果”保留浏览器本地导入功能。选择本次实验的 `results.json`，自动显示原生及可选预处理图表、明细和查找表，不再选择内部 CSV 或多个 table 文件。

访客导入的文件只在浏览器内处理，不发送给服务器、不更新网站。`show/` 中的结果则会随网站发布。刷新或清空后需要重新导入。性能图仅显示完整且通过验证的测量；验证与内部表状态一并保存在同一个文件中。图中编码权重采用本次实验的 `encode_weight`。

本地打开查看器：

```bash
python3 scripts/build_report_site.py
python3 -m http.server 8000 --directory _site
```

浏览器访问 `http://localhost:8000`。也可用 `python3 scripts/build_report_site.py` 构建 `_site/`，供 GitHub Pages 等静态托管发布。发布包包含查看器和 `show/` 中选定的结果，不包含 input/output 的私有数据和内部运行文件。

## 展示个人实验

将已完成实验的 `benchmark/output/<实验名>/results.json` 复制到 `show/<实验名>/results.json`。构建会自动生成展示列表，默认打开第一项，不必手动导入。详情见 [show/README.md](show/README.md)。

每份结果同时保留输入数据集名称、来源、dtype、shape、原始大小、页布局、SHA-256 和 bundle record 元信息。图表和数据集说明使用同一份结果，不依赖原始输入。旧结果缺失的字段保持为空，可从原评测目录重新导出。

## 目录

- `benchmark/input/`、`benchmark/output/`：用户的本地输入与运行结果。
- `benchmark/compression_framework/`：测量、调度、结果整理和 codec 运行框架。
- `benchmark/compressors/`：codec 适配及安装清单。
- `benchmark/autoselection/`：预处理搜索与报告模板。
- `viewer/`：已发布实验展示与访客本地导入共用的可视化网站。
- `show/`：已经选定、随网站发布的个人实验结果。
- `scripts/`：bundle 构建、结果处理及发布工具。
- `tests/`：本地回归测试；推送范围见 [PUSH.md](PUSH.md)。
- `history/`、`blog/`：历史实验资料，不作为用户输入或默认网站内容。

旧的 catalog、profiles、公开数据下载代码仍作为兼容工具保留，不是默认使用流程。当前使用自己的数据，无需下载公共数据集。

代码许可证见 [LICENSE](LICENSE)。
