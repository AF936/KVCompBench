# Benchmark 内部预处理选择引擎

这是统一 benchmark 的可选执行阶段，不是独立的用户命令。

```bash
python kvbench.py benchmark --mode raw --settings benchmark/settings.txt
python kvbench.py benchmark --mode preprocessing --settings benchmark/settings.txt
```

所有模式先使用同一原生测量引擎，再按模式执行搜索。统一入口负责资源配置、输出目录、基线快照、续跑及报告导出。用户配置 `[preprocessing]` 和 `[scheduler]`；内部适配生成的 `search-settings.ini` 可含旧的 autoselection 字段，不应手动编辑它。

`results.json` 包含原生记录、预处理表、失败与 omission 状态，以及报告所需的分组数据。用户仅导入此文件即可查看结果；`index.html` 使用相同报告数据直接离线展示。

内部 CPU/GPU 测量实现、分轮状态和逐 cell 校验继续保留，AutoSelection 仅作为选择策略名称。
