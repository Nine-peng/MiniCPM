# 实验配置

`experiment.example.json` 为设计模板，所有 null 字段需要在对应实验中填写或明确标注不适用。当前没有读取此格式的执行器；实现入口时同步维护字段。

正式配置建议命名 `E00-baseline-<machine>.json`、`E01-quant4-<machine>.json` 等，配置中不得保存密钥或私人路径。按目标后端校验参数，不能假设所有后端都有相同开关。冻结配置后记录 SHA256，修改配置应生成新的 run_id。
