# GM6020 输入功率模型

本仓库收录 GM6020 正转电压模式的功率实验日志、拟合脚本、新旧公式比较和逐行验证结果。功率标签取 MP5857 输入侧实测电压与支路电流的乘积。

## 验证结果

按整档目标转速留出验证，新六项式在全部 12,147 条有效记录上的平均绝对误差由 **1.362 W 降至 0.511 W**。24 V 组由 **1.324 W 降至 0.866 W**。原方法的 60 个达速窗口按窗口平均时，旧式 MAE 为 0.522 W，新式为 0.565 W。逐行验证中，新式最大低估为 7.522 W。当前结果来自历史日志，尚缺独立台架复测。

- [公式、通道定义与验证方法](GM6020PowerValidation/README.md)
- [Word 验证报告](GM6020PowerValidation/GM6020新功率公式与验证报告.docx)
- [全精度系数与来源计数](GM6020PowerValidation/results/coefficients.json)
- [逐行预测与误差](GM6020PowerValidation/results/all_samples.csv)
- [分组误差](GM6020PowerValidation/results/metrics.csv)与[误差分布图](GM6020PowerValidation/results/error_comparison.png)

## 数据

[原始 VOFA+ 日志](raw_vofa/)含 11 份 25 通道 CSV，共 63,247 条原始记录。文件原样保留，包括累计导出产生的重叠行和未通过计量筛选的行。复算按 25 通道数值去重，再筛选计量有效、控制运行且无故障的样本，得到约 12 V 组 7,952 条、约 24 V 组 4,195 条。

- [既有拟合对比工作簿](GM6020_功率公式拟合对比.xlsx)记录旧式系数、去重后的数据与窗口验证。
- [原有有效数据工作簿](GM6020_有效功率数据.xlsx)保留采集期间的整理结果，其中部分来源的记录有重叠。去重后数据请查阅逐行验证明细。
- [旧式逐行回放](GM6020_original_formula_validation.csv)保留此前使用取整系数的结果。
- [采集说明与通道映射](GM6020PowerExperiment/README.md)及[实验与工程计划](实验与工程计划.md)记录原试验口径。

## 复算

在仓库根目录运行。脚本依赖 Python、NumPy 和 Matplotlib，复算输出写入另一个目录，便于与已归档结果比较。

```sh
python -m pip install numpy matplotlib
python GM6020PowerValidation/validate_power.py raw_vofa --output reproduced_results
```
