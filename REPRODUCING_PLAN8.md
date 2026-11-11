# PLAN8 · AlphaPareto 完整方法比较

本分支为 `codex/plan8-full-comparison`，从已验收部署提交继续。算法与原生组合保留；PLAN8 仅在显式设置 `ALPHAX_PROTOCOL=plan8-v1` 时启用共享前复权数据与标签适配，未设置时继续使用原部署入口。

统一协议、冻结预算和后台启动命令位于父项目的 `benchmark/PROTOCOL.md`、`benchmark/plan8-formal.json` 和 `benchmark/README.md`。执行时需将父项目根目录加入 `PYTHONPATH`，并设置 `ALPHAX_SNAPSHOT`。监督器自动设置这些变量并选择独立 GPU。

训练／验证／测试为 2010–2018 / 2019 / 2020–2021，各段剔除末尾 20 个特征日。六个加载器的训练与验证数据已逐字节核对。收益标签按预测日成分掩码计算，未来价格不因调出指数而丢弃。最终预测由共同评估器评分，原生训练指标不替代共同指标。

当前适配改变了统一实验的数据条件，不能把结果直接称为原论文数值复现。原部署验收仍见 `REPRODUCING_LINUX.md`（AlphaPareto 位于其内部同名目录）。长作业和接管状态保存在父项目 `out/plan8/`；AlphaForge 原生公式库另保存在自己的 `out/`。
