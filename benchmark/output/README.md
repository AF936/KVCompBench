# 本地实验结果

默认每次实验保存在 `latest/`。使用 `--output benchmark/output/<name>` 隔离实验。
每个目录生成 `results.json` 和 `index.html`，native/ 和 preprocessing/ 是续跑所需内部状态。
网页只需导入同一份 `results.json`。本目录不随查看网站发布。

结果文件同时保存输入数据集的 dtype、shape、页大小、来源、哈希及 bundle 记录等元信息，展示时无需访问原始输入。将要展示的文件复制到仓库根目录 `show/<实验名>/results.json`，网站构建会将其加入实验列表。
