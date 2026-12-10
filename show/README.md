# 网站展示结果

这里保存已经选择好、准备在网站展示的评测结果。个人输入放在 `benchmark/input/` 或配置指定的外部目录；完整运行结果放在 `benchmark/output/`。

每次实验一个子目录，只需复制同一份结果文件，无需另写数据集说明：

```text
show/
  linear-state-raw/
    results.json
```

`results.json` 同时包含测量数据和输入数据集信息。网站自动生成实验列表，默认打开第一项，实验名称使用子目录名并按路径排序。访客也能导入自己的结果，文件仅在浏览器内处理。

```bash
python scripts/build_report_site.py
python -m http.server 8000 --directory _site
```

访问 http://localhost:8000。构建只复制本目录内名为 `results.json` 的完整性能结果，不复制输入、日志、帧或缓存。结果中保留的来源、路径及硬件信息也会随结果发布，选择展示文件时请一并检查。

推送本目录到 `KVCompBench-lossless` 后，`Publish report website` Actions 工作流会自动构建并部署。部署成功后，main README 中既有的在线报告链接会显示这些结果；无需修改 main 或手写实验列表。

访客可通过“即时添加自己的结果”选择或拖入 results.json，立即查看，文件不会上传到仓库或修改公开展示。

展示中的输入文件夹名称及 README 来自 results.json 的运行时快照，无需将原始 input 复制到 show。
