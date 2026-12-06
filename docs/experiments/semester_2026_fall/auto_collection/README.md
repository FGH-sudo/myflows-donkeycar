# 无人值守采集与两个模拟器的闭环（2026-11-16–17）

本报告记录两件事：为 DonkeySim 和 Udacity 模拟器（term 1，即 [car-behavioral-cloning-paddle](https://github.com/jm12138/car-behavioral-cloning-paddle) 使用的环境）各写一个不需要人操作的数据采集脚本，并打通训练、导出、闭环评估与推理服务链路。设计说明见 [system_design.md 第 11 节](../../../system_design.md#11-第二个模拟器与无人值守采集2026-11-16)。

- 首轮代码：根仓库 1efd9ab（含 936df08 的实现），MyFlows 70113a0；后续采集稳健性与接口扩展见第 6 节。
- 机器：Windows 11、RTX 4060 Laptop GPU（8 GB）。
- DonkeySim 的采集和闭环记录见[默认路网实验](../closed_loop/donkey-auto-001/report.md)。Udacity 新数据集的模型来源、离线指标和实跑结果见[湖区两阶段变速模型评测](udacity-two-stage-20261206.md)。

## 1. 结论

两个模拟器的采集、数据集选择、训练、导出和闭环评估软件链路均已接通。DonkeySim 自动采集的 4,000 帧能训练出在默认短场景中接近现有驾驶模型的模型。Udacity 侧已实现完整的 Socket.IO/Engine.IO 协议服务端、Windows 自动启动器、前视视觉巡线专家、变速采集及 ONNX / FastAPI / gRPC 驾驶接口，并由自动化回归测试覆盖。

按项目约定，默认数据采集由专家控制并产生标签，正式驾驶与闭环评估始终使用模型预测控制，不中途切换专家。

## 2. DonkeySim

### 2.1 采集

```
python -m apps.collect.donkey_auto --name donkey-auto-001 --frames 4000
```

专家是遥测 CTE 的 PD 控制器（kp 0.5、kd 0.35），固定油门 0.2；每段先用 `regen_road` 按种子换一条路，每 2–5 秒加一次 3–8 帧、幅度 0.3–0.8 的转向扰动，标签始终是专家输出。共 4 段、4000 帧，用时约 3.5 分钟，没有一段以失败结束。

| 段 | 种子 | 结束 | 秒 | 保存帧 | 平均 / 最大绝对 CTE |
| --- | --- | --- | --- | --- | --- |
| 0 | 11 | 到时 | 60.0 | 1190 | 0.261 / 0.860 |
| 1 | 12 | 到时 | 60.0 | 1191 | 0.235 / 0.759 |
| 2 | 13 | 到时 | 60.0 | 1191 | 0.214 / 0.953 |
| 3 | 14 | 帧数达标 | 21.9 | 428 | 0.222 / 0.704 |

6.9% 的帧带扰动。标签左转 32.1%、右转 42.4%、直行 25.5%，饱和 0.1%。

### 2.2 训练与闭环

时间块划分（验证 400、测试 400，块长 50、间隔 5，contract 2），ResNet18（cifar stem，120×160）batch 2、lr 1e-3、3 个 epoch，最佳验证转向 MAE 0.0722（第 1 个 epoch）。导出的 ONNX 与现有驾驶模型（`mycar/models/myflow_resnet18_best.onnx`，在 `mycar/data` 上训练）在同一协议下配对评估：4 个默认 reset 场景、每个 30 秒、固定油门 0.2。归档为 [closed_loop/donkey-auto-001](../closed_loop/donkey-auto-001/report.md)。

| 模型 | 碰撞 | 平均存活秒 | 平均距离 | 平均绝对 CTE | 最大绝对 CTE | 出界 |
| --- | --- | --- | --- | --- | --- | --- |
| current-pilot | 0 / 4 | 30.04 | 251.7 | 0.170 | 0.397 | 0 |
| auto-001 | 0 / 4 | 30.04 | 252.1 | 0.188 | 0.394 | 0 |

只用 4,000 帧自动采集的数据、训练 5 分钟，模型的闭环表现与人工数据训练的驾驶模型相当：配对差 Δ平均绝对 CTE +0.018 ± 0.001，两者都没有出界或碰撞。

## 3. Udacity 模拟器接入与视觉专家设计

### 3.1 接入协议与启动器

模拟器是 Socket.IO 1.x 客户端，python-socketio 5 无法与它握手，所以 `apps/sim/udacity.py` 直接用 websockets 实现 Engine.IO 3 服务端。实测事实：遥测字段都是字符串，`steering_angle` 单位是度（= 25 × 命令），图像为 320×160 JPEG；控制命令里的数值也必须是字符串；模拟器每收到一条命令回一帧，不加节拍时本机每秒约 270 帧，所以命令按 20 Hz 发送。自动模式只回传中心相机和车速，没有位置、CTE、碰撞和重置消息。

启动器（`apps/sim/udacity_launcher.py`）：Unity 配置对话框是普通 Windows 对话框，按控件 ID 设置分辨率（640×480）、画质（Fastest，没有路面阴影）和窗口模式后按 Play；命令行的 `-screen-*` 参数不会预选对话框。菜单按钮是 Unity UI，只投递点击消息无效，需要把光标移到按钮上（自动模式按钮在客户区的 (0.5, 0.63)）；投递 ESC 可回到菜单，即重启场景。启动器会先还原最小化窗口，采集脚本在模拟器无法重启时也会保留已存的帧。

### 3.2 视觉专家

专家只看图像（`apps/collect/vision.py`）。在真实画面上调试时确定的事实：

- 车道的消失行是第 73 行，不是天际线（约第 62 行）；车头只占底部约 10 行。
- 沥青的颜色（Lab 的 a/b）很稳定，但 JPEG 留下小于 8 的色度块噪声；左侧黄线太淡，检测不到，所以行驶线以右边缘为参照，间距取起步时的值。
- 过桥时右边缘从车道线跳到桥墙（斜率约 1.6 → 3.4 像素/行），出桥时跳回；跳变须连续两帧一致才接受，桥上行驶线保持不变，出桥后参照间距缓慢回到起步值。
- 模拟器把车放到路面上：每次进入场景的第一帧里，所有边缘斜率都只有落稳后的约 2/3。起步参照因此跳过头 10 帧，取之后 12 帧的中位数。
- 扰动只在连续 40 帧稳定读路后施加，桥上与边缘切换时不加；左右镜像样本（转向取反）可与原帧一并保存以平衡以左转为主的湖区赛道。

## 4. 限制

- Udacity 的横向位置与距离都不是模拟器真值：横向位置来自视觉专家对图像的估计（与专家共用同一把“尺子”），距离由车速积分。
- 视觉专家只在湖区赛道上调过；丛林赛道没有验证。专家偶尔在桥口读不出路面，这一段以丢路结束（采集时场景自动重启；闭环评估的丢路判定为连续 30 帧，即 1.5 秒）。
- 自动启动只支持 Windows，点击菜单时光标会移动约半秒。
- 每个闭环场景都从同一个起点出发，种子只用于记录；Udacity 场景之间的差别只有目标车速或模型控速策略。

## 5. 常用命令参考

在仓库根目录执行（Windows；Udacity 模拟器解压到 `UdacitySimWin/`，见 [development_environment.md](../../../development_environment.md#udacity-模拟器)）。没有模拟器时把采集与驾驶命令的 `--sim` 设为 `fake`，即可在替身上走通同一流程。

```text
# DonkeySim 自动采集
python -m apps.collect.donkey_auto --name donkey-auto-001 --frames 4000

# Udacity 湖区变速自动采集（支持 --resume 续采）
python -m apps.collect.udacity_auto --track lake --name <dataset_id> --speed-range 12 25 --frames 24000 --episode-s 155 --no-perturb

# 合并多份已验收数据集
python -m apps.collect.merge --name <merged_id> --sources <src1> <src2>

# 单次模型驾驶（支持本地 ONNX 或 FastAPI / gRPC 服务 endpoint）
python -m apps.sim.udacity_drive --track lake --model <model.onnx> --model-speed --seconds 240 --out <out_dir>
```

## 6. 采集稳健性与接口审查记录（2026-11-17）

- `TubWriter` 对数据集持有独占文件锁，图片先写临时文件再替换；每 100 帧原子更新 manifest 与元数据，区分 collecting、complete、interrupted。进程硬退出后，`--resume` 从 catalog 恢复已落盘但尚未记入快照的帧，隔离不完整尾行及孤儿图片；完整的损坏记录会拒绝恢复，不覆盖已有图像。
- 续采校验数据集身份、模拟器、图像尺寸、专家及相机标定参数；预算变化记录到 `collection_runs`。两种采集 CLI 均支持 `--resume`、`--max-restarts`，默认最多重试两次，仍受总时限和 episode 数限制。守护进程按 PID 与创建时间清理自有 Unity 进程。
- 采集自检不通过时返回 2，记录 rejected；控制台、AutoPilot 与数据合并拒绝采集中、已中断或明确未通过自检的数据。
- Udacity WebSocket 拒绝网页 Origin 和第二个接管连接；解码前限制图片像素；控制量、车速和采集参数拒绝非有限值。配对评估拒绝无法重启场景的 `--sim remote`，起步标定帧排除出 CTE 统计。
- 训练入口新增 `--init-checkpoint`（同结构权重初始化，优化器与训练位置重新开始）与 `--regression-head spatial`（保留道路特征空间位置）；离线 ONNX 评估按模型声明的空间尺寸与固定 batch 评估；驾驶摘要新增 `checks`（到达时限、零越界、标定后有效 CTE 覆盖率 >= 90% 才返回通过）。
- 回归验证：Windows 与 WSL 自动化测试套件覆盖采集、续采、合并、Udacity 协议、替身模拟器、控制台与 ONNX 导出回归（全部通过）。
