# 实验 B：TPE vs 随机搜索（1,000 帧固定时间块划分 · RTX 4060 实测）

- 实验组 ID：`exp-b-search-1k` · 类型：`search_ablation` · 生成时间：2026-11-26 19:17:04
- 主指标：`val_angle_mae`（越低越好）
- 唯一变化因素：搜索算法（对照组为同分布随机搜索 random_search；实验组为 Optuna TPE，共享相同预热样本且关闭专业规则改序）

## 结论

在 3/3 个完整配对搜索 seed 上，实验组减对照组的确认 val_angle_mae 为 -0.00621 ± 0.010555（实验组优于对照组（超过基线噪声 0.0029352））。

### 限制与核验说明

- 跨搜索 seed 配对差值样本标准差（0.010555）大于差值均值绝对值（0.0062059），各 seed 波动较大，不宣称跨 seed 稳定显著收益。

## 1. 逐搜索 Seed 配对确认结果

| 搜索 seed | 执行顺序 | 对照组均值 (val_angle_mae) | 实验组均值 (val_angle_mae) | 实验组减对照组 | 对照组末轮 MAE | 实验组末轮 MAE | 确认数 C/T · 共同配对 | 实际改序 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | control → treatment | 0.03687 | 0.036645 | -0.00022 | 0.03687 | 0.057758 | C:3/3 · T:3/3 · 3/3 | 0 |
| 1 | treatment → control | 0.055038 | 0.036645 | -0.01839 | 0.062123 | 0.057758 | C:3/3 · T:3/3 · 3/3 | 0 |
| 2 | control → treatment | 0.036645 | 0.036645 | +0.00000 | 0.057758 | 0.057758 | C:3/3 · T:3/3 · 3/3 | 0 |

- 配对差值（实验组减对照组）：均值 **-0.0062059** ± 样本标准差 **0.010555**（完整配对 3/3）
- 对照组跨 seed 均值 ± 标准差：0.042851 ± 0.010555
- 实验组跨 seed 均值 ± 标准差：0.036645 ± 0
- 预先登记基线 seed 间标准差（噪声中位数）：0.0029352

### 锁定推荐配置后的独立测试集汇总（仅作最终复核，不参与选模）

均值与差值使用两组均有测试结果的确认 seed。

| 搜索 seed | 已测配对 / 计划确认 seed | 对照组测试 MAE 均值 | 实验组测试 MAE 均值 | 实验组减对照组（测试集） |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3/3 | 0.047746 | 0.032431 | -0.01531 |
| 1 | 3/3 | 0.05581 | 0.032431 | -0.02338 |
| 2 | 3/3 | 0.032431 | 0.032431 | +0.00000 |

## 2. 实际 GPU 成本、有效/失败统计与人工介入

| 搜索 seed | 组别 | Campaign ID | 推荐配置 | 训练 GPU (s) | 排队等锁 (s) | 评测 GPU (s) | 总 GPU (s) | 有效/失败/无效 | 预检拒绝 (0s) | 回滚/重试 | 人工介入 |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| 0 | control | `exp-b-search-1k-s0-ctrl` | batch=2, lr=0.000699, num_workers=0 | 186.3 | 0.0 | 14.5 | 200.8 | 14/0/0 | 0 | 0/0 | 0 |
| 0 | treatment | `exp-b-search-1k-s0-treat` | 人工基线（复用实测） | 146.3 | 0.0 | 10.1 | 156.5 | 11/0/0 | 0 | 0/0 | 0 |
| 1 | control | `exp-b-search-1k-s1-ctrl` | batch=2, lr=0.000577, num_workers=0 | 189.7 | 0.0 | 15.2 | 205.0 | 14/0/0 | 0 | 0/0 | 0 |
| 1 | treatment | `exp-b-search-1k-s1-treat` | 人工基线（复用实测） | 155.5 | 0.0 | 11.1 | 166.7 | 11/0/0 | 0 | 0/0 | 0 |
| 2 | control | `exp-b-search-1k-s2-ctrl` | 人工基线（复用实测） | 157.5 | 0.0 | 10.1 | 167.7 | 11/0/0 | 0 | 0/0 | 0 |
| 2 | treatment | `exp-b-search-1k-s2-treat` | 人工基线（复用实测） | 155.9 | 0.0 | 10.2 | 166.0 | 11/0/0 | 0 | 0/0 | 0 |

- 对照组汇总（3 个 campaign）：训练 GPU **533.6 s**，排队等锁 0.0 s，独立评测 39.9 s，累计总 GPU **573.5 s**；有效/失败/无效 39/0/0，预检拒绝 0（0 s），回滚/重试 0/0，人工介入 0
- 实验组汇总（3 个 campaign）：训练 GPU **457.7 s**，排队等锁 0.0 s，独立评测 31.5 s，累计总 GPU **489.1 s**；有效/失败/无效 33/0/0，预检拒绝 0（0 s），回滚/重试 0/0，人工介入 0

## 3. 预算内最佳验证值曲线（横轴：累计训练 GPU 秒）

![best_vs_gpu_seconds](figures/best_vs_gpu_seconds.png)

## 4. 小样校准清单与全量 49-Trial 预算推算参考

- 校准 campaign：`pilot-1k-20261125`（清单文件：`docs/experiments/semester_2026_fall/autopilot/pilot-1k-20261125/calibration_manifest.json`）
- 1,000 帧小样实测（`base_width=16, epochs=2`）：单 trial 平均 GPU **13.52 s**，中位数 12.635 s，最大 21.468 s，CuPy 显存池峰值 629.4 MB；本组采用共用预算：搜索名额 6 / 260.0 s，确认预留 6 trial / 260.0 s，单次超时 90.0 s。
- **全量 10,000 帧正式 49-Trial 预算外推**（基准：`runs/autopilot/formal-full-002/campaign.json (13 trials, 11,659 s GPU)`）：
  - 结构：`3 基线 + 40 搜索 + 6 确认（3 候选确认 + 3 基线确认）= 49 trials/组`
  - 单 trial 均耗 896.8 s → 每策略 49 trial 约需 **43945.5 s（≈ 12.21 小时）**（另计独立评测）
  - 推荐显式阶段上限：`search_seconds_budget=44842.0 s`，`confirm_seconds_budget=7534.0 s`，`trial_timeout_s=2400.0 s`

## 5. 跨组一致性核验与可复算清单

- `split_hash`：一致（6/6 有记录；`c79822c4d87cb29d`）
- `val_hash`：一致（6/6 有记录；`3740aef55c8a6289`）
- `data_hash`：一致（6/6 有记录；`73053b1f12439637`）
- `image_content_digest`：一致（6/6 有记录；`922ce3afc220c830`）
- `code_hash`：一致（6/6 有记录；`6004f113be8ff25d`）
- `experience_snapshot_sha256`：一致（6/6 有记录；`5be01703310cae1c`）

### 文件 SHA-256 清单

- `exp-b-search-1k-s0-ctrl/campaign.json`: `f5271ae81dbf62fa4ee932a25e8eafaa2c6cfe27c5639e60c271d52ada307b8c`
- `exp-b-search-1k-s0-ctrl/events.jsonl`: `e9355d8925d3a1ff78036c36646050880bdda67ec888fdc0d4f7b59336a5183b`
- `exp-b-search-1k-s0-ctrl/report/confirmation.json`: `fd1104e8604bb42b7e7ac3ecaaef82bd923dd540bd82c2296eed475f2cfd9cf1`
- `exp-b-search-1k-s0-ctrl/report/report.md`: `97f6b641211ece3f8ffb198abec80c0fc556cc8cbe328590067b3d42f74b9fcd`
- `exp-b-search-1k-s0-ctrl/report/test-eval/evaluation.json`: `6ad01b97b965bee274434bb629ae7ee672f87baf14e1472385f45bb6581e38a9`
- `exp-b-search-1k-s0-treat/campaign.json`: `6c2a9540047c6eb8d5eec01362df723113c0a0d1b6eac4dc336296194c18f369`
- `exp-b-search-1k-s0-treat/events.jsonl`: `4726cd682bf45cd89d1cc9ddbc0d968d1fc0155610de41de4d08f96b7014a0e0`
- `exp-b-search-1k-s0-treat/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-b-search-1k-s0-treat/report/report.md`: `46000561eb86030ab11418f6f61cb624e056874a18671d6fce17c9e8f87b563b`
- `exp-b-search-1k-s0-treat/report/test-eval/evaluation.json`: `db6ee25a93c22500af15b79593e9a44a280f2eff40b89466a2495d0ecbae2808`
- `exp-b-search-1k-s1-ctrl/campaign.json`: `9f15bd8cc637a2efb2c8303bfa2def83ff23e51ab0bd99c8399f1b416a21d447`
- `exp-b-search-1k-s1-ctrl/events.jsonl`: `27b28278e5f0f77cec24e2109aa17e1baeb4ba783bd21771b0fc02f29ed23c17`
- `exp-b-search-1k-s1-ctrl/report/confirmation.json`: `dccdafb1de9cb31e2f44de30f45deba67ed8064ae854a9a331014c74a3388779`
- `exp-b-search-1k-s1-ctrl/report/report.md`: `b33e409a115790e9d4647ee3a43e52d29c1747febfc557e103ddfbf7cfd25db0`
- `exp-b-search-1k-s1-ctrl/report/test-eval/evaluation.json`: `601f05a2ef2569e5f0e4ac2036c6dc37a2b8cb139fae6e9cab5b11b811794cbc`
- `exp-b-search-1k-s1-treat/campaign.json`: `17274c0120095c254acb8b9e3b1c74702dddea1f4de3ce0b1bff32cdcb17ae35`
- `exp-b-search-1k-s1-treat/events.jsonl`: `936de822e1d56623229c1e28b958097e500eca6c2eb9c6b098dcab807c6ac89b`
- `exp-b-search-1k-s1-treat/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-b-search-1k-s1-treat/report/report.md`: `f545d5c1a5ed2c5254be87f7243a8ed23eac23496d89e0698882aa6053cf9968`
- `exp-b-search-1k-s1-treat/report/test-eval/evaluation.json`: `bbeab9e24b01cd4ff62eb07e5f1bed148bc8592c683097c98974ab35242bb1c1`
- `exp-b-search-1k-s2-ctrl/campaign.json`: `949da945f3ad1ee500528b723998768499a667b8305e3588639b8f0c8d58caf1`
- `exp-b-search-1k-s2-ctrl/events.jsonl`: `0f0b8b4aea2ff6156107d92b11af02f4e7758e408b748b393a5d1f6de0e44037`
- `exp-b-search-1k-s2-ctrl/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-b-search-1k-s2-ctrl/report/report.md`: `5bedeb3738380b0edefe2f8a0b5d6d28289fafb5bf22b803745270375bc60704`
- `exp-b-search-1k-s2-ctrl/report/test-eval/evaluation.json`: `07e4c54246235d1f0d30cbf7333f010f2c30a591246c87be264726cfe2902d4f`
- `exp-b-search-1k-s2-treat/campaign.json`: `0dc870e11439d0ac7e0456dd4f1261de8b650da4f5bfafc97791ea0a55ae131b`
- `exp-b-search-1k-s2-treat/events.jsonl`: `15d4ac346749a9a328bfcc7bc004acbfe05cf2c2acc644a245bdbcf040e98553`
- `exp-b-search-1k-s2-treat/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-b-search-1k-s2-treat/report/report.md`: `452cef0f77865f5f30b0998150bdd1f0affb76ee78a4ab1f6ec3b85077e85997`
- `exp-b-search-1k-s2-treat/report/test-eval/evaluation.json`: `f24eb77dcd94bc7838fef00c3fdae52ef8a9c0f1abe4c87279e69960f7f281e2`
- `split:runs/autopilot/splits/donkey-1000-val100-test100-tb20g5c2-s42.json`: `c79822c4d87cb29df0443c4892b933ede81735201a5dae4279a2386e7aeddaa1`
