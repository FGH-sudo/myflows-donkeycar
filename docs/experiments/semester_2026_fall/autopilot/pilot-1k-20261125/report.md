# 小规模联调校准报告：pilot-1k-20261125（1,000 帧固定时间块划分 · RTX 4060）

本报告记录 Section 3「先做小规模联调」在 NVIDIA GeForce RTX 4060 Laptop GPU（8,188 MiB）上的实测校准数据，用于冻结实验 A（逐轮反馈消融）与实验 B（TPE vs 随机搜索）的共用预算参数，并给出全量 10,000 帧 49-trial 正式实验的预算清单与外推。

## 1. 数据与固定协议

- 原始运行档案：`runs/autopilot/pilot-1k-20261125/`
- 校准清单：`docs/experiments/semester_2026_fall/autopilot/pilot-1k-20261125/calibration_manifest.json`
- 数据划分：`runs/autopilot/splits/donkey-1000-val100-test100-tb20g5c2-s42.json`（`time_block`，`block_size=20`，`gap=5`，`contract=2`；训练 **725** 帧、验证 **100** 帧、独立测试 **100** 帧、边界隔离 **75** 帧）
  - `split_hash`: `c79822c4d87cb29df0443c4892b933ede81735201a5dae4279a2386e7aeddaa1`
  - `val_hash`: `3740aef55c8a62891e2cf0f00077cf466318e8f77f48d066e374ce228ad882c7`
  - `test_hash`: `2937e6c69c8e14d7a7363f52fd24eee5aea2098535fb94f7fc7e926b5e4c6c65`
  - `data_hash`: `73053b1f124396378fc344352ac7adf2e71038950d1bd8ac5824d1557887b26e`
  - 图像内容摘要 `image_content_digest`（1,000 张原图，5,710,489 字节，0 缺失）：`922ce3afc220c83080226c0a5102c595fbe0dbef339bb3cf04f49059e98f4cc8`
  - 初始经验库快照 `experience_snapshot`（4 条资源事实）：`5be01703310cae1c377c9d8a34884d3af2b8ebd02373cd11f0f76bd2079b8249`
- 模型与固定参数：ResNet18 (`cifar` stem, `base_width=16`, `fp32`, `cuda_native_register`, `epochs=2`, `best_metric=val_angle_mae`)；人工基线 `lr=0.001, batch=2, num_workers=0`；对照不变式开启（`rollback.enabled=false`, `rollback.oom_half_batch=false`, `llm.enabled=false`）。

## 2. RTX 4060 实测计时、显存与基线噪声

| 指标 | 实测值 |
| --- | ---: |
| 总 trial 数 / 尝试次数 | 12 / 12（全部 valid，0 失败，0 重试） |
| 单 trial GPU 均值 / 中位数 / 最大值 | **13.52 s** / 12.64 s / 21.47 s |
| 累计训练 GPU 秒（不含排队） | 162.24 s |
| 排队等锁时长（单列） | 0.01 s |
| 独立测试集评测 GPU 秒（单列并计入总额） | 11.23 s |
| 累计总 GPU 秒（训练 + 独立评测） | **173.47 s** |
| CuPy 显存池峰值上限 | 629.4 MB（8,188 MiB GPU） |
| 人工基线 seed `[1, 2]` 验证转向 MAE | **0.02745 ± 0.00294**（吞吐 CV 5.3%） |
| 最佳候选 `t003`（`lr=0.000708, batch=2`）确认 MAE（`[101, 102]`） | 0.03477 ± 0.00255（末轮 MAE 0.06542）；基线 0.03805 ± 0.01378 |

## 3. 冻结的 1,000 帧配对实验共用预算与全量 49-Trial 外推清单

| 项目 | 1,000 帧实测配对协议（实验 A / B 共用） | 全量 10,000 帧 49-Trial 外推（参照 `formal-full-002`） |
| --- | --- | --- |
| 数据划分 | `time_block` 1,000 帧（725/100/100） | `time_block` 10,000 帧（7,680/1,000/1,000） |
| 模型宽度 / 轮数 | `base_width=16`, `epochs=2` | `base_width=64`, `epochs=3` |
| 阶段名额结构 | `2 基线 + 6 搜索 + 6 确认（3 候选 + 3 基线）= 14` | `3 基线 + 40 搜索 + 6 确认（3 候选 + 3 基线）= 49` |
| 搜索 / 确认 / 筛选种子 | `search=[0,1,2]`, `base=[1,2]`, `screen=1`, `confirm=[101,102,103]` | `search=[0,1,2]`, `base=[1,2,3]`, `screen=1`, `confirm=[101,102,103]` |
| 单 trial 超时 | `90 s`（> 4× 实测最大值 21.5 s） | `2,400 s` |
| 搜索 / 确认显式时长预留 | `search=260 s` / `confirm=260 s` / `wall=720 s` | `search=44,842 s` / `confirm=7,534 s` |
| 显存上限 / 异常停止规则 | `max_gpu_memory_mb=7600`；`divergence_windows=3`, `factor=3.0`, `explosion=100.0`, `hang=120 s` | 同左 |
| 单策略预计占卡时长 | ~140–190 s GPU（~3.3–3.8 min 墙钟） | **43,945.5 s（≈ 12.21 小时）**（按 `formal-full-002` 11,659 s / 13 trial 推算） |

## 4. 关联实测配对报告

- 实验 A（逐轮反馈消融）：[`../exp-a-feedback-1k/report.md`](../exp-a-feedback-1k/report.md)
- 实验 B（TPE vs 随机搜索）：[`../exp-b-search-1k/report.md`](../exp-b-search-1k/report.md)
