# 自有输入数据

将自己的文件放入 `benchmark/input/`，结果写入 `benchmark/output/`。两者是本地工作目录，不随网站发布。

复制 `settings.example.txt` 为 `settings.txt`，在 `[benchmark_datasets]` 中填写文件名和块字节数，并为每个文件添加 `[dataset:文件名]`。

## Raw bundle（混合 dtype、linear state）

使用 `python scripts/build_raw_bundle.py --input /path/to/tensors --output benchmark/input/my_bundle.pt --block-bytes 1048576` 构建。

```ini
[benchmark_datasets]
my_bundle.pt = 1048576

[dataset:my_bundle.pt]
layout = raw_bundle
```

仅运行 byte-oriented codec；保留原始字节和 record 边界。此类输入使用 raw-only 模式。

## Tensor KV

输入为 BF16 或 FP8 tensor，或含 `data` tensor 的 `.pt` 字典。FP8 scales、轴顺序和 KV 语义必须与实际数据一致，不要套用其他模型的布局。

```ini
[benchmark_datasets]
my_cache.pt = 131072

[dataset:my_cache.pt]
layout = kv
dtype = bf16
page_tokens = 32
axes = layer,kv,batch,head,token,dim
kv_semantics = separate
```

上面的六维轴仅为示例；按真实 tensor 配置。预处理只适用于具有相应语义的 KV 输入。原生 KV snapshot 使用框架的 native_kv 配置。

## 输入信息随结果保存

来源信息直接从输入 `.pt` / raw bundle 内嵌的 metadata、provenance 及各 record 提取，不从 README 或评测配置填写，不根据文件名推断模型。原始元信息保存在 `results.json` 的 `datasets[].input_metadata`，提取字段及其在元数据中的位置保存在 `input_information`。缺失信息标为“输入未提供”；不同记录值不一致时保留全部来源，不任意选择。

运行时提取真实 dtype、shape、大小并计算输入 SHA-256，页布局作为评测配置另行保存。Raw bundle 同时保留每条 record 的原始 dtype、shape、来源及已有哈希。`storage_dtype = raw_bundle` 表示字节容器，`original_dtypes` 表示真实原始类型。`[dataset:文件名]` 只负责 layout、分页等运行配置，描述字段不会覆盖输入来源。

网站展示和本地导入共用这些信息；将结果放入 `show/` 后，无需另外复制原始数据或编写数据集说明。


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
