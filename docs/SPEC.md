# 系统契约与接口规范 (`SPEC.md`)

## 1. 数据输入契约

每条真空结晶罐糖膏采样记录包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `pan_id` | `str` | 结晶罐编号（如 `PAN-A1`） |
| `lot_id` | `str` | 煮糖批号（如 `LOT-2026-01`） |
| `sample_ts_ms` | `int` | 采样毫秒时间戳 |
| `brix_raw` | `float` | 实测折光锤度（°Bx） |
| `temp_c` | `float` | 糖膏温度（°C） |
| `supersaturation` | `float` | 过饱和度比值 |
| `crystal_pct` | `float` | 晶粒含量百分比 |
| `vacuum_kpa` | `float` | 罐内真空度（kPa） |
| `seeding_target` | `float` | 起晶控制目标响应 |
| `pan_weight` | `float` | 样本置信权重（>0） |
| `is_pad` | `bool` | 微批尾部补齐标记 |

## 2. 状态与版本契约

- 规则版本记录（`RuleProfile`）：包含 `rule_version`、`revision`、`reference_temp_c`、`brix_temp_coeff`、`ridge_lambda`、`base_lr`、`max_grad_norm`、`falsegrain_z_limit`。
- 提交批次必须携带 `batch_id`、`rule_version`、`expected_revision` 与 `idempotency_key`。
- 发生规则回滚或迟到结晶罐撤回时：
  - 对应 `rule_version` 之后的新版本提交记录及检查点标记为 `frozen`；
  - 被撤回的 `pan_id` 写入撤回账本并从后续活跃分片合并中剥离；
  - 撤回罐所在批次及其之后的全部提交批次（梯度血缘后缀）一律冻结，等待恢复入口按提交顺序重放；
  - 对受影响批次重建安全检查点并记录对账差异。
- 分段恢复契约（`pan_recovery_coordinator`）：
  - 恢复入口只恢复系统判定可重放的批次：含撤回罐的批次标记 `tainted`（重算矩并将撤回罐乘数置零），不含撤回罐且血缘可续的批次标记 `clean`（沿用原矩与门控乘数逐位重放），缺少归约工件的批次标记 `blocked`；
  - 可恢复批次按原提交顺序组成释放前缀，每个前缀的权重必须与“故障罐从未报样”的对照账本严格相等（容差 1e-9）；
  - 账本维护单调递增的 `recovery_epoch`，任何提交/回滚/审计写入都会推进纪元；恢复以计划捕获的纪元为栅栏提交，纪元不匹配时返回 `StaleRecoveryEpochError`，旧重放结果不得生效；
  - 恢复提交将批次置为 `recovered`、写入 `recovery_events` 与新的活跃检查点，保留原冻结检查点用于审计。

## 3. CLI 子命令规范

- `python3 -m massecuite_grad.cli demo`：运行多罐微批起晶对齐流程并输出 JSON 摘要（含批间最大偏差、有效/隔离罐数、版本修订号、对账编号）。
- `python3 -m massecuite_grad.cli bench --items 1500 --batch-size 50`：运行可配置规模的线性吞吐、P95 延迟与 `tracemalloc` 峰值内存探测。
- `python3 -m massecuite_grad.cli fault-replay`（别名 `fuzz`）：执行乱序、变切批、补齐槽位、大基线偏移、失效传感器与迟到撤回故障回放校验（含分段恢复对拍）。
- `python3 -m massecuite_grad.cli recovery-replay`：故障罐撤回后分段恢复全链路对拍，校验每个释放前缀与“从未报样”对照权重逐位相等、纪元栅栏生效。
- `python3 -m massecuite_grad.cli recovery-bench`：以同负载原始归约流程为上限，测量恢复的耗时与 `tracemalloc` 内存峰值。
- `python3 -m massecuite_grad.cli serve --host 0.0.0.0 --port 8000`：启动标准库 HTTP API 服务。

## 4. HTTP API 规范

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 存活与 SQLite WAL 状态检查 |
| `GET /routes` | 已注册 HTTP 路由清单 |
| `GET /api/v1/pan/state` | 当前激活规则版本、修订号、起晶控制权重及冻结状态 |
| `POST /api/v1/pan/batches` | 提交多罐微批记录，返回归约权重、分片合并摘要与审计编号 |
| `POST /api/v1/pan/policies/rollback` | 回滚至目标规则版本（可附带迟到罐撤回列表），冻结陈旧批次并返回恢复权重 |
| `GET /api/v1/pan/recovery/plan` | 返回系统判定的恢复计划：tainted/clean/blocked 分类、可恢复批次与分段释放窗口、捕获的恢复纪元 |
| `POST /api/v1/pan/recovery/execute` | 在纪元栅栏下重放并原子安装可恢复批次检查点；纪元过期返回 409 且旧结果不生效 |
| `GET /api/v1/pan/audit` | 返回近期归约前后对账记录与撤回隔离明细 |
| 其他路径 | 返回 `404 Not Found` |
