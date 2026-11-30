# PLAN10 原生因子导出

父仓库已确认 PLAN-0010。冻结已有池，仅以本仓库原生公式／算子导出每列原始因子值，不重新挖掘、不使用原池权重及动态筛选。

入口：`export_plan10.py`（AlphaPareto 位于 `AlphaPareto/` 子目录）。需设置 PYTHONPATH 为父仓库及本仓库原生模块路径，调用父仓库 `alphax_benchmark.plan10_export`。正式队列、连续日期、逐日成分、因果检查与缓存由父仓库 `operations/plan10.py` 管理；复跑及参数见父仓库 `operations/PLAN10.md`。

验收：五个冻结池共 100 个公式均能原生解析；seed 0 六个 2019 年特征日导出通过，数据轴、20 列和因果检查有效。各方法输出保留其原生数值语义。
