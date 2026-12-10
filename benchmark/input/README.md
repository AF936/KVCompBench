此目录存放个人输入数据集；请按 ../DATASETS.md 配置输入。

目前保留为空，个人配置 `../settings.ready.local.txt` 指向本目录，不复制其他磁盘的数据。

评测结果生成到 `../output/`，其中已选定要展示的 `results.json` 再复制到仓库根目录 `show/<实验名>/`。输入数据不随网站发布。


## 按文件夹组织输入数据

每套输入放在 `benchmark/input/<数据集名称>/`，目录内放 `README.md` 和 `.pt` 文件。例如：

```text
benchmark/input/my-capture/
  README.md
  short_conv.pt
  recurrent.pt
```

README 用于说明模型、原始数据集或数据库、采集步骤、软件环境、硬件、设备和采集时间。它属于输入目录中的作者说明；张量属性和已有 metadata 仍从数据文件自动提取，二者分别保留，不互相覆盖。

在运行配置中使用相对于 input 的路径，分别配置每个文件的布局和页大小：

```ini
[benchmark_datasets]
my-capture/short_conv.pt = 1048576
my-capture/recurrent.pt = 1048576

[dataset:my-capture/short_conv.pt]
layout = raw_bundle

[dataset:my-capture/recurrent.pt]
layout = raw_bundle
```

页面按第一层文件夹名称分组展示来源；点击输入名称会展开该组 README 原文和已评测文件清单。组内各文件仍独立测量，同名文件可以位于不同组。README 按纯文本安全展示，保留 Markdown 原文，不执行其中 HTML 或脚本。

运行时将 README 原文、相对路径、SHA-256，以及各文件的来源元信息、形状和输入哈希保存到 `results.json`，因此导入结果或发布到 show 后无需访问原始 input。修改 README 后需要重新运行以更新结果快照。没有 README 的历史平铺输入仍兼容，页面明确提示未提供说明。
