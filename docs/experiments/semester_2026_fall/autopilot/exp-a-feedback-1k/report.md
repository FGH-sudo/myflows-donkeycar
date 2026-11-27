# 实验 A：逐轮反馈消融（1,000 帧固定时间块划分 · RTX 4060 实测）

- 实验组 ID：`exp-a-feedback-1k` · 类型：`feedback_ablation` · 生成时间：2026-11-26 19:17:03
- 主指标：`val_angle_mae`（越低越好）
- 唯一变化因素：逐轮反馈是否可改序候补池（对照组按冻结初始顺序依次运行；实验组从同一池与初序出发，按 Finding 与规则优先选中池内未运行配置）

## 结论

在 3/3 个完整配对搜索 seed 上，实验组减对照组的确认 val_angle_mae 为 +0.00000 ± 0（两组持平（落在基线噪声 ±0.0029352 内））。 实验组共记录 13 次实际改序。

### 限制与核验说明

- 配对差值均值（0）绝对值未超过预先登记的基线 seed 间标准差（0.0029352），差值落在基线噪声范围内，不宣称显著提升。

## 1. 逐搜索 Seed 配对确认结果

| 搜索 seed | 执行顺序 | 对照组均值 (val_angle_mae) | 实验组均值 (val_angle_mae) | 实验组减对照组 | 对照组末轮 MAE | 实验组末轮 MAE | 确认数 C/T · 共同配对 | 实际改序 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | control → treatment | 0.036003 | 0.036003 | +0.00000 | 0.056441 | 0.056441 | C:3/3 · T:3/3 · 3/3 | 5 |
| 1 | treatment → control | 0.036645 | 0.036645 | +0.00000 | 0.057758 | 0.057758 | C:3/3 · T:3/3 · 3/3 | 4 |
| 2 | control → treatment | 0.036645 | 0.036645 | +0.00000 | 0.057758 | 0.057758 | C:3/3 · T:3/3 · 3/3 | 4 |

- 配对差值（实验组减对照组）：均值 **0** ± 样本标准差 **0**（完整配对 3/3）
- 对照组跨 seed 均值 ± 标准差：0.036431 ± 0.000371
- 实验组跨 seed 均值 ± 标准差：0.036431 ± 0.000371
- 预先登记基线 seed 间标准差（噪声中位数）：0.0029352

### 锁定推荐配置后的独立测试集汇总（仅作最终复核，不参与选模）

均值与差值使用两组均有测试结果的确认 seed。

| 搜索 seed | 已测配对 / 计划确认 seed | 对照组测试 MAE 均值 | 实验组测试 MAE 均值 | 实验组减对照组（测试集） |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3/3 | 0.041479 | 0.041479 | +0.00000 |
| 1 | 3/3 | 0.032431 | 0.032431 | +0.00000 |
| 2 | 3/3 | 0.032431 | 0.032431 | +0.00000 |

## 2. 实际 GPU 成本、有效/失败统计与人工介入

| 搜索 seed | 组别 | Campaign ID | 推荐配置 | 训练 GPU (s) | 排队等锁 (s) | 评测 GPU (s) | 总 GPU (s) | 有效/失败/无效 | 预检拒绝 (0s) | 回滚/重试 | 人工介入 |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| 0 | control | `exp-a-feedback-1k-s0-ctrl` | batch=2, lr=0.000708, num_workers=0 | 186.5 | 0.0 | 15.1 | 201.6 | 14/0/0 | 0 | 0/0 | 0 |
| 0 | treatment | `exp-a-feedback-1k-s0-treat` | batch=2, lr=0.000708, num_workers=0 | 184.1 | 0.0 | 15.2 | 199.4 | 14/0/0 | 0 | 0/0 | 0 |
| 1 | control | `exp-a-feedback-1k-s1-ctrl` | 人工基线（复用实测） | 129.5 | 0.0 | 9.5 | 139.0 | 11/0/0 | 0 | 0/0 | 0 |
| 1 | treatment | `exp-a-feedback-1k-s1-treat` | 人工基线（复用实测） | 146.7 | 0.0 | 9.7 | 156.4 | 11/0/0 | 0 | 0/0 | 0 |
| 2 | control | `exp-a-feedback-1k-s2-ctrl` | 人工基线（复用实测） | 149.3 | 0.0 | 10.4 | 159.7 | 11/0/0 | 0 | 0/0 | 0 |
| 2 | treatment | `exp-a-feedback-1k-s2-treat` | 人工基线（复用实测） | 134.1 | 0.0 | 9.7 | 143.8 | 11/0/0 | 0 | 0/0 | 0 |

- 对照组汇总（3 个 campaign）：训练 GPU **465.2 s**，排队等锁 0.0 s，独立评测 35.0 s，累计总 GPU **500.2 s**；有效/失败/无效 36/0/0，预检拒绝 0（0 s），回滚/重试 0/0，人工介入 0
- 实验组汇总（3 个 campaign）：训练 GPU **464.9 s**，排队等锁 0.0 s，独立评测 34.6 s，累计总 GPU **499.5 s**；有效/失败/无效 36/0/0，预检拒绝 0（0 s），回滚/重试 0/0，人工介入 0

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

- `exp-a-feedback-1k-s0-ctrl/campaign.json`: `57f16acba1aecfc3fd56a41fdb152d8c3db40c62a6784702bd35a31aa2892489`
- `exp-a-feedback-1k-s0-ctrl/events.jsonl`: `3a5a0ae75b433047bdf57ebb9c1b048266f779b114b5e6ed54d5fc5694f260dc`
- `exp-a-feedback-1k-s0-ctrl/report/confirmation.json`: `6c0c8036a19efdf049350534c4f83646ca1e02f491cc90204facbc64ff124d2f`
- `exp-a-feedback-1k-s0-ctrl/report/report.md`: `ac30b1d6a20978241d4e25b2247ce9285bd6bbc1c81185da9337f729eb6f736b`
- `exp-a-feedback-1k-s0-ctrl/report/test-eval/evaluation.json`: `304e4f16ffa3a62efba387d14738c080117c0ca19c9d05207cc4e7860fc97eb4`
- `exp-a-feedback-1k-s0-treat/campaign.json`: `cbf12de62f14f757873826244b01f612668585b6d9cd3aa26a099782391e6cb3`
- `exp-a-feedback-1k-s0-treat/events.jsonl`: `ecb1da29922812ebf27df7633142ab1b474c6fd2144e22033c314d2a43f0329d`
- `exp-a-feedback-1k-s0-treat/report/confirmation.json`: `6c0c8036a19efdf049350534c4f83646ca1e02f491cc90204facbc64ff124d2f`
- `exp-a-feedback-1k-s0-treat/report/report.md`: `01c2b10c61837d431fa39c8d8935aa4c8e4ad7112bcfe4512b4740f426b9ca5c`
- `exp-a-feedback-1k-s0-treat/report/test-eval/evaluation.json`: `90e0adcf98bc8dbc41cab7c06bf738bd8b12d5f5528a367e4e45fc0d5e40bbb2`
- `exp-a-feedback-1k-s1-ctrl/campaign.json`: `2d4c34aa7890db3d44ada8bf848276f8a9e44f8135df4d0dbe7cb6bdca7517aa`
- `exp-a-feedback-1k-s1-ctrl/events.jsonl`: `18ddc8b10e7a16cea46d7f9f457d1527bb004a5a9aa76fea407af32e513290cc`
- `exp-a-feedback-1k-s1-ctrl/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-a-feedback-1k-s1-ctrl/report/report.md`: `b71680f0068dba4483f1738d28e47345a7a7ac0e77eac2988304c960d6aaf42a`
- `exp-a-feedback-1k-s1-ctrl/report/test-eval/evaluation.json`: `974496d97514519c56503c4522d391133bfe1560f15f83b08e2a615e22c536c1`
- `exp-a-feedback-1k-s1-treat/campaign.json`: `042a6a4851b078b1e8fd920bd729b4c0ad6ecdf7f98545b1c0849da43a27f000`
- `exp-a-feedback-1k-s1-treat/events.jsonl`: `9414f5fe29d9c8d862bffe38a5dac5577e67d727deb05eaddd84fe446b8522ac`
- `exp-a-feedback-1k-s1-treat/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-a-feedback-1k-s1-treat/report/report.md`: `c5320f9adb3f3aa53bd1c7e953d09b2107cf7e3c871f3c07346207d84ce99e01`
- `exp-a-feedback-1k-s1-treat/report/test-eval/evaluation.json`: `f8b26badcc802f89785578acd6a4aeee57bdd33817ce92616ffea9385b8a91f3`
- `exp-a-feedback-1k-s2-ctrl/campaign.json`: `5c6e854eff659e0fdc5c2c7e037fa8c5b87e7ebc0577d40b6cedc363ac621dc9`
- `exp-a-feedback-1k-s2-ctrl/events.jsonl`: `436ec3c66726892d0b5500db0b1907cdaa10933dce470c1a36adaf34ad361539`
- `exp-a-feedback-1k-s2-ctrl/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-a-feedback-1k-s2-ctrl/report/report.md`: `2353171a1f569fbb05eab6f283b0dd689f3cb19cafd27b3ea8c9468ae41d2ac1`
- `exp-a-feedback-1k-s2-ctrl/report/test-eval/evaluation.json`: `e4d1a7bf36fac9ca541213ecf834aa1e0410e8717e956ef5a61f5674cf6691ad`
- `exp-a-feedback-1k-s2-treat/campaign.json`: `30c6cd74e8fa2011d03de880bad9475e233fa82f5da71db58e58e5e37fb2f547`
- `exp-a-feedback-1k-s2-treat/events.jsonl`: `b63fce00a4acfe2f8d66fd4d064659a18283e4c274e03641a1b7ae6172fe94aa`
- `exp-a-feedback-1k-s2-treat/report/confirmation.json`: `32a7b3ebf78784acd7aceb0eba533e2ebe98f36d9decee50110d38bc1abf474d`
- `exp-a-feedback-1k-s2-treat/report/report.md`: `1e7765d942b4edce173de7de4720554d8dd6fd378f94e81808987142aa9c878c`
- `exp-a-feedback-1k-s2-treat/report/test-eval/evaluation.json`: `7a5e9eee99548a838c79c28bea0df8eaecad9e4d2be23cf71545fd9746fc1929`
- `split:runs/autopilot/splits/donkey-1000-val100-test100-tb20g5c2-s42.json`: `c79822c4d87cb29df0443c4892b933ede81735201a5dae4279a2386e7aeddaa1`
