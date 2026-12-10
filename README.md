# KVCompBench

**Lossless compression benchmarking and configuration selection for LLM KV caches**

[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)


Compressing the KV cache is one of the most effective ways to cut the memory footprint and data-movement cost of LLM serving. Most widely used approaches quantize the cache and accept some loss of accuracy. KVCompBench studies the complementary, lossless route: codecs that reconstruct every byte exactly, carry no accuracy risk, and stack on top of quantized caches. It benchmarks user-supplied KV caches and tensor states under consistent frame boundaries, correctness checks, and timing rules. BF16 and scaled FP8 support semantic KV paging; other numeric tensor collections can use byte-oriented raw measurements.

## Key findings

- **Preprocessing matters as much as the codec.** Earlier experiments observed effective-throughput improvements of up to 34% and regressions exceeding 10%; these are historical observations, not guarantees for new inputs. AutoSelection searches codec and preprocessing combinations jointly and reports the Pareto frontier.
- **Lossless stacks on quantization.** Scaled FP8 E4M3FN/E5M2 caches (data and scales together) still compress losslessly with byte-exact reconstruction, so lossless compression composes with quantization instead of competing with it.
- **Every reported number is verified.** Each measured page is decompressed and checked byte for byte; unverified results are never reported.

## What KVCompBench covers

- **Data:** user-provided PyTorch, NumPy, Safetensors, raw bundles and byte streams, including nested K/V and heterogeneous states. See the exact compatibility boundaries in [input formats](benchmark/DATASETS.md).
- **Codecs:** 20+ CPU and GPU codecs, including Zstd, LZ4, Snappy, ZipNN, nvCOMP, and LC, combined with 17 reversible preprocessing configurations.
- **Metrics:** compression ratio and encode/decode throughput, with byte-exact verification of every measured page.
- **AutoSelection:** adaptive preprocessing search with Pareto-frontier and knee-point analysis.

Detailed documentation: [installation management](benchmark/compression_framework/INSTALLATION.md), [measurement caching](benchmark/compression_framework/MEASUREMENT_CACHE.md), [codec plugins](benchmark/compression_framework/PLUGINS.md), and [AutoSelection usage](benchmark/autoselection/README.md).


## 安装与运行

首次使用时只需运行环境引导脚本。它会检测 Linux x86-64 上的 NVIDIA 驱动：有可用驱动时创建 CUDA 13 项目虚拟环境，否则创建 CPU 环境。系统 Python、PyTorch、CUDA 和已有 Conda 环境都不会被修改。

```bash
git clone --branch KVCompBench-lossless https://github.com/AF936/KVCompBench.git
cd KVCompBench
python3 scripts/setup_environment.py --plan
python3 scripts/setup_environment.py
```

Linux/macOS 使用 `python3`；Windows 将命令中的 `python3` 换成 `python`。

默认 CUDA 预设安装已发布 RTX 5090 结果所使用的 codec 包；Linux CPU 默认安装可在 CPU 上构建的完整包集合，Windows/macOS 默认使用最小可移植集合。首次配置需要网络，只使用 Python 标准库启动，不要求系统预先安装 PyTorch 或 NumPy。可显式使用 `--preset core`、`--preset cpu` 或 `--preset full`；若要在 3060 或其他 RTX 5090 主机上复现当前发布选择，可运行 `--profile cuda13 --preset rtx5090`。

3060 的参考环境已记录在 [reference environment](benchmark/environments/rtx5090-3060-cuda13.json)：Ubuntu 22.04.5、Python 3.10.12、PyTorch 2.9.1+cu130、CUDA 13.0、NumPy 2.2.6、NVIDIA 595.84 和 GCC 11.4。管理安装本身不安装显卡驱动；Windows 用户可直接使用 CPU 环境，若需要 CUDA codec，应在 WSL2 中运行引导脚本。详细选项和安装边界见 [安装说明](benchmark/compression_framework/INSTALLATION.md)。

将输入放入 `benchmark/input/<数据集名称>/`，可同时放入说明来源的 `README.md`。复制 `benchmark/settings.example.txt` 为 `benchmark/settings.txt`。数据集列表为空时自动发现输入；常见 tensor 字段、嵌套 K/V、混合 state、NumPy 和 Safetensors 无需统一改成 `data` 字段。有轴元数据时按 KV 分页，未知语义按原始字节运行 raw；也可明确配置字段、轴和页大小。兼容范围与示例见 [自有数据配置](benchmark/DATASETS.md)。

```bash
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only --validate-only
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --cpu-only
```

GPU codec 需要可用的 NVIDIA 驱动；CUDA 运行时由项目虚拟环境提供，不要求系统单独安装完整 CUDA toolkit。

统一使用 `benchmark`：`--mode raw` 仅测量原生 codec；`--mode preprocessing` 自动完成原生测量，再进行预处理选择与测量。可在 `[benchmark]` 中设置 `mode`，命令行优先。预处理参数位于 `[preprocessing]`，资源配置统一位于 `[scheduler]`。Raw bundle 仅使用 raw 模式。

```bash
python3 kvbench.py benchmark --mode preprocessing --settings benchmark/settings.txt
python3 kvbench.py benchmark --mode raw --settings benchmark/settings.txt --plan
```

`--output benchmark/output/my-run` 指定一个完整实验目录；默认 `benchmark/output/latest`。目录包含统一的 `results.json`、可离线打开的 `index.html`、`native/` 内部测量及可选的 `preprocessing/` 搜索状态。两种模式都生成相同 schema 的结果文件。重复运行时原生测量按 fingerprint 续跑；预处理用 `round_mode = resume` 续跑已有轮次，首次运行用 `new`。

旧的 `run`、`autoselect`、`cli` 入口已移除。

## 查看自己的结果

网站默认展示 `show/` 中已选定的实验，可切换查看；“即时添加自己的结果”保留浏览器本地导入功能。选择本次实验的 `results.json`，自动显示原生及可选预处理图表、明细和查找表，不再选择内部 CSV 或多个 table 文件。

访客导入的文件只在浏览器内处理，不发送给服务器、不更新网站。`show/` 中的结果则会随网站发布。刷新或清空后需要重新导入。性能图仅显示完整且通过验证的测量；验证与内部表状态一并保存在同一个文件中。图中编码权重采用本次实验的 `encode_weight`。

本地打开查看器：

```bash
python3 scripts/build_report_site.py
python3 -m http.server 8000 --directory _site
```

浏览器访问 `http://localhost:8000`。也可用 `python3 scripts/build_report_site.py` 构建 `_site/`，供 GitHub Pages 等静态托管发布。发布包包含查看器和 `show/` 中选定的结果，不包含 input/output 的私有数据和内部运行文件。

## 展示个人实验

将已完成实验的 `benchmark/output/<实验名>/results.json` 复制到 `show/<实验名>/results.json`。推送到 `KVCompBench-lossless` 后，GitHub Actions 自动构建和部署网站；部署完成后，`main` 中现有的在线报告链接会显示更新。构建自动生成展示列表，默认打开第一项，不必手动导入。详情见 [show/README.md](show/README.md)。

每份结果同时保留评测机器的 CPU/GPU、操作系统、Python、PyTorch、NumPy、CUDA 和 codec 安装信息，与输入来源 README 一起展示。旧结果缺失的环境不能从当前机器补写。报告保留 Pareto 图、普通明细表和查找表，不生成热力图。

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

## Authors

- **Xinyang Liu** — lead developer and maintainer. Beijing Institute of Technology; joining the University of Chinese Academy of Sciences as a Ph.D. student.
- **Zedong Liu** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Xinyang Ma** — Institute of Computing Technology, Chinese Academy of Sciences.
- **Dingwen Tao** — Institute of Computing Technology, Chinese Academy of Sciences.

KVCompBench is developed by the High-Performance Data Systems and Software Group (HPDSS) at the Institute of Computing Technology, Chinese Academy of Sciences.


## License

KVCompBench is released under the [BSD 3-Clause License](LICENSE).
