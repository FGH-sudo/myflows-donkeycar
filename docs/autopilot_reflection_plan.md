# AutoPilot 下一阶段开发计划（反思、工具与同预算实验）

规划草案 · 2026-11-25 · 根仓库 `1d83aba` · MyFlows `470a343`

**第一项交付是重放一次真实训练失败及其恢复过程。** 开发者应能从同一条记录查明异常始于哪一步、哪条证据触发判定、为什么选这个恢复点，以及下一次尝试是否验证了修正。随后在同一块 GPU、相同数据与预算下，分别测量逐轮反馈和 TPE 搜索带来的变化。

本文页码均为 PDF 阅读器从 1 开始的文件页序。第 23 讲的工程主线是规则驱动的串行训练调优，第 25 讲把反思具体化为采集外部证据、按标准核验、修改配置并再次测量。下文的排期、接口名和实验预算是本项目的实施建议。[第 23 讲《概述与 Agent 系统》](<深度学习框架-23 AutoPilot 1 概述-Agent系统.pdf>) · [第 25 讲《反思模式与工具》](<深度学习框架-25 AutoPilot 2 反思模式与工具.pdf>)

## 1. 从现有实现出发

| 课件落点 | 当前可以复用什么 | 下一步补什么 |
| --- | --- | --- |
| 第 23 讲第 19、46–48、55–62 页，六部件、五个专业子 Agent 和共享状态 | `AutoPilotService` 已按 baseline、explore、exploit、confirm 推进。五个专业子 Agent 共用 `Evidence`、`Finding`、`Proposal`。campaign、trial、attempt 均有持久化记录。 | 把观测、推断、未知项和实际动作关联到每一次 attempt。用同一组输入验证课程节点与现有服务的行为。 |
| 第 23 讲第 27–32、65 页和第 25 讲第 7、16、25、45 页，监控、判定与回滚 | 已有入队预检、在线异常检测、结束校验、基础设施重试和健康 TrainingState 回滚。`RuleRefine` 已能把诊断连到派生 trial 和前后指标。 | 补齐策略早停的独立语义、失败尝试的核验记录，以及回到已验证配置的路径。把已有诊断链扩展到失败与恢复。 |
| 第 25 讲第 30、35、40、49 页，四个执行动作与字段规则 | 训练由 `Executor` 交给 `JobManager`。指标采集、独立评测、断点校验也均有入口。dsh 已有单独的 MCP 工具和权限分类。 | 给内部执行动作登记参数、返回值、证据与副作用，供五个专业子 Agent 和 Reporter 共用。 |
| 第 23 讲第 49–50 页和第 25 讲第 12、21 页，策略对照与消融 | 策略入口已有分层抽样 `candidate_list` 和 Optuna TPE。Reporter 已计算候选与人工基线的配对差。 | 增加同分布随机搜索基线、反馈开关与跨 campaign 对照报告。分别回答反馈和搜索策略各贡献了多少。 |

现有分工可以直接沿用。GPU Monitor 读取资源曲线，Operator Optimization 分析算子基准，PS Training 比较分布式吞吐与同步开销，Transfer Learning 分析冻结策略和负迁移，Benchmark 从多种子基线估计噪声。[既有 Agent 规格](autopilot_agent_spec.md) · [调度主循环](../apps/autopilot/service.py) · [专业子 Agent 注册](../apps/autopilot/agents/__init__.py) · [规则细化](../apps/autopilot/strategies/rule_refine.py) · [结果确认](../apps/autopilot/reporter.py)

下列 `runs/` 链接指向本机运行档案，正式调优与驾驶结果另有仓库内的归档报告。

- **回滚已有真实样例。** `e3-rollback-demo/t003` 第一次尝试在第 30 步检测到 loss 爆炸，记录的异常起点是第 1 步。系统回到第 0 步，将学习率从 5.0 降至 0.5，第二次尝试通过校验。第一次尝试的进程退出码为 0，足见复核还需读取 loss 和在线停止原因。它也是首个回放样本。[本机 trial 记录](../runs/autopilot/e3-rollback-demo/trials/t003/trial.json)
- **调参有基线，算法间的收益仍待测。** `formal-full-002` 用分层候选策略执行了 13 个 trial。候选在共同确认种子 2、3、4 上的验证转向 MAE 减去人工基线为 **+0.00033 ± 0.02665**（配对差的均值 ± 样本标准差），原实验保留人工基线。另有独立的 `tpe-demo` 已跑通 TPE。两次 campaign 的预算和条件各异。[正式调优报告](experiments/semester_2026_fall/autopilot/formal-full-002/report.md) · [本机 TPE 配置与状态](../runs/autopilot/tpe-demo/campaign.json)
- **驾驶闭环已有独立证据。** Route B 的 w24 模型在 Udacity Lake、12 mph 下跑满 360.04 秒，记录到 0 次越界。当前 AutoPilot 也已接入可选的结束后闭环评测。本轮可用它复核最终模型，搜索时仍以固定验证集的转向 MAE 选模。[Route B 闭环报告](experiments/semester_2026_fall/route_b_driving/README.md)

## 2. 开发顺序和交付物

以下按一名开发者估算，工程时间与 GPU 机时分开安排。前三项完成后即可演示第 23 讲末页的 Monitor、Critic、Rollback 小例子。

| 优先级与工作 | 依赖 | 预计工程时间 | 完成标志 |
| --- | --- | ---: | --- |
| P0 · 1　每次尝试的证据契约 | 现有日志和两份历史档案 | 1–2 人日 | 从 `t003` 打开两次尝试，分别看到事实、判断、动作和原始依据。旧档案可读。 |
| P0 · 2　统一四个执行动作 | 工作 1 的字段约定 | 1–2 人日 | 控制台启动的 campaign 走同一套执行入口，重复调用或重启接管时，同一作业只提交一次。 |
| P0 · 3　判定、回退与课程演示 | 工作 1、2 | 2 人日 | 正常完成、按策略早停、数值失败三个样例分别走到预期分支，能重放恢复决定。 |
| P1 · 4　随机基线和实验预算 | 工作 1、3 | 2–3 人日 | 从控制台创建成对的实验，预览搜索空间、种子、阶段预算和唯一变化的因素。 |
| P1 · 5　配对实验与报告 | 工作 4、小样耗时 | 1–2 人日，另计机时 | 完成两项对照，报告同时给出每次重复的分数、耗用 GPU 时间、失败和证据。 |

### 工作 1　把一次判定落到具体证据

沿用 `campaign.json`、`trials/<id>/trial.json`、各 `attempt-<n>/` 和 `events.jsonl`。现有报告可回放 GPU 空闲告警，服务在尝试循环退出后才写最终 `trial_result.json` 和 `verdict.json`。计划在**每次尝试结束、清理恢复状态之前**写入带版本的判定记录，trial 继续提供汇总。事件沿用 `seq`，补齐来源、对象、摘要和证据位置，让网页上的一次判定能追到指标文件中的步或行。[存储实现](../apps/autopilot/memory.py) · [证据汇总](../apps/autopilot/evidence.py)

| 共享字段（拟定） | 内容、范围和写入方 |
| --- | --- |
| `run_id`、`config`、`metrics` | Executor 记录 campaign / trial / attempt、请求参数和本次生效参数、训练 seed、划分及评测器指纹。Monitor 写带单位的有限数值和来源。当前任务是转向回归，采集 loss 与 `val_angle_mae`，训练步间尚无验证结果时留空。 |
| `observation`、`inference`、`unknowns` | 采集方写事实及引用，例如日志中的步数、loss、GPU 峰值、退出码。Critic 写命中的规则、阈值与推断。缺测项记录字段名和原因，如显存采样不可用，保留空值。 |
| `decision`、`verification` | Critic 给出 `pass / early_stop / fail`。只读 Verifier 保存核验与排名资格。缺必需证据的结果标为 `invalid`，已知失败沿用平台、代码、训练、配置四类原因。用户取消、预检拒绝和预算跳过保留各自的调度状态。 |
| `budget`、`stop`、`rollback_target` | Scheduler 写阶段、剩余名额与秒数，Executor 写停止来源及发生步。回滚计划写目标 trial / attempt / step、校验摘要与参数改动。配置回退另记所引用的已验证配置。 |

以 `run_id + 判定轮次` 关联记录和事件。写入中断后，可从已有 attempt 和 job ID 补齐记录。对于旧运行，按需从原始文件构造视图，标明哪些是历史记录、哪些由当前规则回放得到。已清理的断点仅展示当时留下的校验信息，缺少的内容列入 `unknowns`。

### 工作 2　让执行层提供四个有边界的动作

下表为项目内部拟用的接口。先让现有服务通过这四个入口运行，再让专业子 Agent 读取结构化返回。Planner 只提交配置与动作请求。dsh 继续使用已有白名单，课程演示与对照实验设 `llm.enabled=false`。[现有执行器](../apps/autopilot/executor.py) · [现有 dsh 工具定义](../apps/autopilot/dsh/tooldefs.py)

| 拟用动作 | 输入与现有入口 | 输出与约束 |
| --- | --- | --- |
| `start_training` | 经预检的配置、固定划分、attempt 标识 → `Executor.submit`、`JobManager` | 返回 job ID 与运行目录。训练走独立子进程和现有 GPU 串行队列，重启按同一 attempt 接管。 |
| `collect_metrics` | attempt、读取游标 → `OnlineMonitor`、`summarize_attempt` | 返回训练与 GPU 指标、单位、步数、原始文件引用及缺测原因。相同游标可重读。 |
| `run_evaluation` | 已登记的模型、数据划分、评测器版本 → `apps.train.evaluate_donkey`，按需接入已有驾驶评测 | 返回样本数、指标、退出状态及证据。独立测试在选模锁定后运行。评测器收到白名单参数并使用固定版本。 |
| `read_checkpoint` | 状态所在的 trial、attempt 与步数 → `trial_states`、`verify_training_state` | 只读返回步数、清单摘要及完整性校验结果。Verifier 核对它与异常起点、损失记录是否相容，实际恢复由下一次训练调用执行。 |

带副作用的训练和评测请求需要持久化派发标识。作业记录写入该标识，服务重启后可凭它找回已经提交的 job。集成测试应在“作业已提交、attempt 尚未写回”的位置中断一次，再恢复并核对队列与预算。

**不可逆操作走已有控制台待确认机制。** 新的课程实验把删除或覆盖数据与检查点、扩大配额或占用他人 GPU、更改评测口径或目标、改动划分或测试集四类请求交给 Reporter 展示影响范围。现有服务在 trial 结束时清理临时 TrainingState，在 campaign 结束时按基线与前两名裁剪模型。创建课程实验时应列明保留范围，由操作者确认清理策略，未获授权的删除仅生成待处理项。已开跑实验的目标和划分保持可追溯，修改请求确认后创建关联的新 campaign。规则在已确认预算内自行排队，dsh 发起训练仍沿用现有审批。[状态与校验](../apps/autopilot/state.py) · [控制台接口](../apps/console/autopilot_api.py)

### 工作 3　跑通 Monitor、Critic、Rollback

| 输入情形 | 期望分支与验收 |
| --- | --- |
| 正常完成 | Verifier 核验必需日志、曲线和该协议要求的模型产物，检查样本数、划分、后端、有限指标与退出原因。验证通过才进入排名。 |
| 按策略早停 | 读取训练端已有的 `stopped_early`、触发 epoch、最佳指标与已训练样本数，区别于人为取消和异常停止。合法早停单列，能否参评由预先冻结的实验协议决定。补测提前结束与原计划样本数不同的情况。 |
| NaN 或发散 | 记录异常起点。可恢复的单进程 trial 从异常前已校验的 TrainingState 产生新 attempt，并记录实际学习率。在分布式、状态损坏或无健康快照时记录原因。若已有同划分、同代码的有效配置，Planner 可退回该配置并引用原结果。需要用新 seed 验证时，从头启动新 trial 并计入预算。 |
| OOM、基础设施中断、预算耗尽 | OOM 可按现有策略派生减半 batch 的新 trial。平台故障按预算做有限重试。预算用尽则归档已完成的证据。每次操作都能追到父 trial 和原因。 |

Verifier 按第 23 讲的完整性、一致性、异常、复现、归档五项记结果。复现由 Scheduler 按预算安排同配置同 seed 的复测，Verifier 比较预定容差。复测带上原 trial ID 与重复序号，使普通候选仍按指纹去重，同一次复测在重启后也只排一次。新 seed 的效果确认另列。课程演示对同一问题最多做三轮判定，达到上限就记录原因并结束该次处理。复核轮次、基础设施重试和修改参数后的恢复尝试分别计数。[结束校验](../apps/autopilot/verifier.py) · [回滚策略](../apps/autopilot/rollback.py) · [训练端结果格式](../apps/train/train_myflows_donkey.py)

课堂交付采用一个最小 PocketFlow 示例，将相同的 Monitor、Critic、Rollback 规则封成可单测的节点。用服务和示例分别回放同一份固定输入，比对判定序列、恢复步、有效参数与最终指标。检查每个 Action 有后继或明确终态，并在两轮之间重建节点，验证状态可从共享记录恢复。生产调度继续由现有服务负责。[第 23 讲第 55–65 页](<深度学习框架-23 AutoPilot 1 概述-Agent系统.pdf>)

## 3. 工作 4–5 的实验协议

**首轮用 DonkeyCar 转向回归，主指标取所选 checkpoint 的验证转向 MAE，越低越好。** 固定 `best_metric=val_angle_mae`，保存末轮 MAE 供核对。沿用人工基线 `lr=0.001`、`batch=2`、`num_workers=0`。各组共用模型、训练轮数、预处理、GPU、两仓代码版本、评测脚本及时间块划分。现有 `data_hash` 覆盖清单或文件名，正式对照另存本批图像内容摘要，以便复核数据快照。每组从同一份经验库快照开始，之后独立落盘，避免后跑的组读取前组的结论。[配置校验](../apps/autopilot/spec.py) · [时间块划分](../apps/common/splits.py) · [指纹实现](../apps/autopilot/provenance.py)

| 实验问题 | 对照组 | 实验组 | 唯一变化 |
| --- | --- | --- | --- |
| A　相同预算内，逐轮反馈会改变最终质量吗？ | 启动前冻结候选池与顺序，依次运行。 | 使用同一候选池与初始顺序。每轮按已有 Finding 与规则建议，优先选中池内尚未运行的配置。无匹配建议就取原序下一项。 | 反馈能否改变下一次选择。两组使用相同预检、故障处置、确认流程。记录每次实际改序及依据。 |
| B　TPE 相对随机搜索有多少收益？ | 新增可复现的随机策略。学习率按对数均匀分布抽取，batch 按同一离散集合抽取，舍入和去重规则与 TPE 对齐。 | 复用现有 TPE，从相同起始样本出发，之后按已完成的有效 trial 更新提议。 | 搜索算法。两组关闭专业规则对候选顺序的修改，第一版只搜索 lr、batch。已有分层 `candidate_list` 可作为附加参照。 |

A 可用 21 个对数等距学习率（`1e-4` 到 `1e-3`）与 batch `{1, 2, 4}` 组成 63 个配置。排除人工基线后仍有 62 个，足以观察固定预算下次序的影响。B 的两组都使用上述学习率上下界内的连续分布及相同 batch 集合。两项实验各自配对，分别报告结果。两项中均对数值异常执行相同的停止规则，参数变更型回滚及自动 OOM 派生在对照模式关闭，防止静态组意外变成自适应组。[分层候选实现](../apps/autopilot/strategies/candidate_list.py) · [TPE 的分布与预热](../apps/autopilot/strategies/tpe.py)

随机策略需接入 `validate_spec`、Planner 的策略选择及控制台新建页，共用现有参数校验与配置指纹。跨 campaign 的汇总器读取各组的 `confirmation.json` 和预算记录，普通 campaign 的 Reporter 继续生成单次实验报告。

**实验预算与种子**

1. **先做小规模联调。** 用 `mycar/data` 的固定 1,000 帧子集、2 个基线 seed、最多 6 个搜索候选跑通记录和报告，测得每次占卡时间。将两组共用的 GPU 秒数、单次超时、显存上限、异常规则和确认预留量写入实验清单，再启动比较。
2. **单独预留确认预算。** 第 25 讲第 12 页以 40 组说明固定预算。本方案把它定义为每种策略最多 40 个搜索候选，共同预热候选计入其中。以 3 个基线 seed、1 个推荐配置、3 个全新确认 seed 为例，连同新 seed 上的人工基线，每种策略最多运行 `3 + 40 + 3 + 3 = 49` 个 trial。现行 Planner 的 explore 阶段有 70% 总预算阈值，对照模式需要显式分配搜索和确认额度，防止 TPE 提前退出。[阶段推进](../apps/autopilot/planner.py) · [预算核算](../apps/autopilot/scheduler.py)
3. **按实际成本对齐。** 所有训练 attempt 按实际运行秒数计费，含失败与重试，排队等锁另列。独立评测的占卡成本单列并计入总额。搜索名额或阶段时限用尽即转入确认，运行中以单次超时和阶段剩余时间中较短者为限。两组按相同规则扣除被预检拒绝的候选名额，记录拒绝原因和零 GPU 用量。报告以累计占卡秒数为横轴，画出截至当时的最佳验证值。历史全量 campaign 的训练尝试共计 11,659 秒，按相同平均耗时粗估，每种策略跑 49 个 trial 约需 12.2 小时，另计独立评测。全量运行沿用项目已有的机器空闲窗口约定。[历史预算记录](../runs/autopilot/formal-full-002/campaign.json)
4. **按搜索种子配对。** 建议至少 3 个独立搜索 seed，按相同 seed 配对并轮换两组执行顺序。训练种子另行固定，例如人工基线用 `[1, 2, 3]`，筛选用 `1`，推荐配置与人工基线在 `[101, 102, 103]` 上配对确认。若某组最终推荐人工基线，就采用它在这三个新 seed 上的实测值。所有组锁定推荐配置后再汇总独立测试结果。重复或确认不全时标出实际配对数量。

**报告验收。** 对每个搜索 seed，先算推荐配置在三个确认 seed 上的平均验证 MAE，再算“实验组减对照组”。列出每个差值、均值与样本标准差、预算内最佳值曲线、实际 GPU 秒、有效/失败 trial 数、回滚或重试次数及人工介入次数。用预先登记的基线波动与确认完整度解释差值。若反馈没有改变顺序、确认不全或差值落在噪声内，分别如实说明。工程验收看协议是否执行、结果能否复算，优化收益由数据决定。

## 4. 验收入口与归档

撰写本计划时，在当前代码基线上运行了以下 **32 项既有测试，全部通过**。范围包括规则预检与结束校验、监控触发细化、NaN 后从健康状态恢复，以及 TPE 条件候选。系统用例使用临时目录与训练替身。这是开发前的回归基线，新接口和两项消融仍属于计划交付。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -q `
  tests.system.test_autopilot_rules `
  tests.system.test_autopilot_campaign.DiagnosisLoopTest.test_full_campaign_with_monitor_triggered_refinement `
  tests.system.test_autopilot_e3.RollbackTest.test_nan_rolls_back_to_the_last_healthy_state_with_half_lr `
  tests.system.test_autopilot_e3.TPEStrategyTest.test_proposals_are_inside_unique_and_conditional
```

| 验收层级 | 开发完成时应有的证据 |
| --- | --- |
| CPU 与历史回放 | 正常、早停、发散、缺证据及损坏断点均有预期分支。模拟进程重启和重复事件后，已完成的尝试与预算只计一次。重放旧档案时原始文件哈希一致。 |
| 控制台集成 | 从现有“新建 campaign”页创建协议，在详情查看判定、原始依据、修正和复核。停止、恢复或重新生成报告均可沿同一 trial 找回记录。[新建页](../apps/console/web/src/pages/autopilot/NewCampaign.tsx) · [详情页](../apps/console/web/src/pages/autopilot/CampaignDetail.tsx) |
| 真实小样与两项对照 | 原始配置、事件、逐次指标、预算与 checkpoint 索引存入 `runs/autopilot/<campaign_id>/`。跨组清单记录所有 campaign ID 和文件哈希。把可复算的逐 seed 表、结论、限制归入 `docs/experiments/semester_2026_fall/autopilot/<实验名>/report.md`。 |

完成以上交付后，再依据长短训练的排名一致性决定是否试逐次减半或 Hyperband。两者改变 Scheduler 分配给单个候选的训练预算，需要单独对照。MCTS 的状态与回报定义留作后续研究。[第 23 讲第 49–50 页](<深度学习框架-23 AutoPilot 1 概述-Agent系统.pdf>)
