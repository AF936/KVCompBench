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
