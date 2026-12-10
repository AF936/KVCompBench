# 本地实验结果

默认每次实验保存在 `latest/`。使用 `--output benchmark/output/<name>` 隔离实验。
每个目录生成 `results.json` 和 `index.html`，native/ 和 preprocessing/ 是续跑所需内部状态。
网页只需导入同一份 `results.json`。本目录不随查看网站发布。
