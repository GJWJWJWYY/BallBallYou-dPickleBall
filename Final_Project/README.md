# Final_Project：独立 dPickleBall PPO 训练系统

> External paths: keep data, outputs, and the Unity build outside the project
> directory. Set `DPICKLEBALL_DATA_DIR`, `DPICKLEBALL_OUTPUT_DIR`, and
> `DPICKLEBALL_UNITY_PATH`, or use the matching command-line options documented
> in the root README.

这个目录是一套独立实现，不 import 旧的 `PPO/`、`DreamerV3/`、`Samples/` 代码。除仓库内源码和配置外，它可能读取三类外部资源：

- 人工数据：由 `DPICKLEBALL_DATA_DIR` 或 `--data-dir` 指定
- Unity build：由 `DPICKLEBALL_UNITY_PATH` 或 `--unity-env-path` 指定
- 已有训练状态：由 `DPICKLEBALL_OUTPUT_DIR` 或 `--output-dir` 指定；其中可能包括 `checkpoints/` 下的 `bc_final.pt`、`latest.pt`，以及 `model_pool/` 中的模型池索引和对手副本

缓存、rollout、checkpoint、日志、benchmark 和可视化统一写入
`DPICKLEBALL_OUTPUT_DIR` 或 `--output-dir` 指定的目录。未指定时仍使用
`Final_Project/outputs/`，这是为了兼容旧流程；新运行建议始终指定仓库外的输出目录，避免把大体积运行产物写进源码树。若要继续训练或用 `bc_final` / `latest` 等名称加载模型，必须继续指向保存相应 checkpoint 和 model pool 的同一个输出目录。

> 训练全程使用 **FP32**，已经彻底删除 AMP / BF16 / autocast / GradScaler，从源头上避免混合精度带来的数值不稳定。命令里不再有 `--amp`、`--amp-dtype` 之类的参数。

## 输入表示

策略网络输入是单通道 signed mask 的 32 帧堆叠，形状为 `[32, 51, 131]`，类型为 `float32`。每帧的值固定为：

- 拍面：`1.0`
- 拍柄：`0.5`
- 球：`-1.0`
- 球轨迹：`-0.5`
- 背景：`0.0`

右侧智能体会先把画面水平镜像成 canonical left-view，再送入同一个共享权重模型。右侧动作在 canonical 动作和真实环境动作之间转换时，会交换左右移动和旋转方向的 `1 <-> 2`，上下动作不变。

## 两条奖励流（这是理解整套训练的关键）

奖励本身只是“每一帧写下的一个数字”，它不是梯度。从奖励到梯度要经过四道工序：①给分 → ②按折扣因子回传成 return → ③减去 critic 基线得到 advantage → ④advantage 乘上“动作 log 概率的梯度”才成为真正的梯度。本系统有**两条独立的奖励流**，各自走完这四道工序，最后把两条流的 advantage 合并去驱动策略：

| | score 流（小分） | shape 流（塑形） |
|---|---|---|
| 含义 | 真正的胜负目标 | 稠密引导信号 |
| 折扣因子 γ | `0.997`（看得远，得分滞后久） | `0.985`（看得近，提示即时） |
| critic 头 | `score_critic` | `shape_critic` |
| 奖励来源 | 引擎判分，稀疏 `±1` | 规则计算（见下），稀疏脉冲 + 稠密项 |

两条流用**各自的 γ** 做 GAE，advantage 在合并前**分别归一化**（`norm_adv_separately`），再按 `ppo_shape_adv_weight` 加权相加，避免稠密的 shape 把稀疏的 score 淹没。两条 critic 头只对应两个折扣 **horizon**，不随奖励项数目增加。

### shape 奖励的组成

shape 奖励 `[T,2]`（左右各一份）= 稀疏过界脉冲 + 稠密逐帧项，全部由画面 mask 事后计算，对人工数据和 rollout 数据使用**同一套函数** `rewards.compute_shape_reward_pair`。每个智能体只在自己 canonical left-view 的左侧 `51×65` 防守区内计算（右侧智能体用镜像帧复用同一套左视角几何）：

- **过界脉冲（`±0.5`）**：黄球稳定从一侧转移到另一侧时，在跨过去那一帧给源侧 `+0.5`、目标侧 `-0.5`。球归属侧的判定阈值由 `0.90` 调到 **`0.80`**，其余参数（源侧稳定 `15` 帧、目标侧稳定 `25` 帧、允许 `5` 帧 gap）不变。
- **击球奖励（`+0.2`）**：拍面/拍柄像素与**球**（不含球轨迹）相邻（Chebyshev 距离 ≤ 1）时，在**接触的上升沿**给一次 `+0.2`——但**只有当这次接触把球打向对手**（接触后 `shape_hit_lookahead_frames` 帧内球质心向 `+x`/中间移动）才给分。这样“碰一下却让救不回来的球继续往外滚”不会得分，只有真正的回球才算。
- **球-拍距离塑形（势能法 PBRS，幅度上限 `0.2`）**：势能 `Φ = 0.2·(1 − d/65)`，`d` 为球到拍的最短像素距离；奖励为 `F = γ·Φ(s') − Φ(s)`，`γ` 与 shape 流相同（`0.985`）。用 PBRS 而非裸距离分，使“贴脸不出手”无法刷分，且理论上不改变最优策略。
- **球的势能塑形（PBRS，范围 `[-0.3, 0.3]`）**：`Φ = 0.3·(2·球质心x/(W−1) − 1)`，球越靠近对手侧 Φ 越大；同样以 `F = γ·Φ(s') − Φ(s)` 给出。
- **漏球惩罚（逐帧、随深度递增、封顶 `shape_miss_penalty_cap=0.5`）**：在左视角防守区内，当球开始滑到拍后时**逐帧**惩罚。倍数 `m = 拍最左列 − 球最右列 + 3`（即还重合约 3 像素时 `m=1`，每往后 1 像素 `m+1`），单帧惩罚 `= min(m × shape_miss_penalty_per_pixel, 0.5)`。它是个**“活的”每帧成本**，球一旦被推回拍前就立刻停——所以漏了又补救回来的球只会被轻罚；封顶避免铁定丢的球无限累加。只看球（`-2`），不看绿色轨迹。

所有 PBRS 项在 score/done 边界帧和序列最后一帧被置零，保证 telescoping 不跨回合；边沿触发项在回合边界重置“上一帧状态”。

## 关键实现

- `preprocess.py`：颜色 mask、signed mask 编码、右侧镜像、预处理可视化。
- `model.py`：IMPALA-style CNN，三个独立动作 head，两个 value head；含 `categorical_kl`（KL-to-BC 用）与逐样本动作 CE。
- `rewards.py`：过界脉冲、稠密 shape 奖励、PBRS、`compute_gae`、MC 折扣 return（BC value 目标）、胜负小局标注。
- `bc_dataset.py`：行为克隆数据集；actor 只学“本侧赢了的小局”，两个 value head 仍在全量数据上用 Monte-Carlo 折扣 return 训练。
- `train_bc.py`：行为克隆入口；随机切 10% 验证集，按验证集动作准确率挑最优作为 `latest.pt`。
- `collect_rollouts.py`：多进程 Unity 采样，只用模型作为双方策略，不使用规则/随机机器人。
- `ppo_buffer.py`：rollout 数据集、`episode_start` 边界堆叠、score/shape GAE materialization。
- `train_ppo.py`：CleanRL-style PPO；`initial` 阶段带稳定化（见下）。
- `policy_pool.py`：checkpoint 保存（含断点续跑的训练状态 `extra`）、latest 管理、模型池登记。
- `benchmarks.py`：人工数据扫描、模型速度/参数量、Unity 环境容量测试。

## 常用命令

所有命令建议从工作区根目录运行。先手动激活环境，例如 `conda activate dpickleball`。下面的 `/path/to/...` 和 `D:\path\to\...` 都是占位路径，运行前应替换为本机路径：

- 人工数据目录必须包含训练所需的 `.npy` 录制文件。
- 外部输出目录必须可写；要续训或按 `bc_final` / `latest` 名称加载模型时，该目录还必须包含对应的 `checkpoints/`，pool 阶段还需要配套的 `model_pool/`。
- Unity 命令必须指向当前平台可执行的 Training 或 Competition build；Linux 无图形界面运行时还需要 `xvfb-run`。

运行单元测试：

```bash
python -B -m unittest discover Final_Project/tests
```

生成预处理可视化和统计（需要人工数据目录）。以下写法适用于 POSIX shell：

```bash
MPLCONFIGDIR=/tmp/matplotlib-final-project python -m Final_Project.preprocess --visualize --summary --max-files 1 --data-dir /path/to/human-data --output-dir /path/to/dpickleball-output
```

PowerShell 等价写法：

```powershell
$env:MPLCONFIGDIR = Join-Path $env:TEMP "matplotlib-final-project"
python -m Final_Project.preprocess --visualize --summary --max-files 1 --data-dir "D:\path\to\human-data" --output-dir "D:\path\to\dpickleball-output"
```

行为克隆 smoke test（需要至少一个人工数据文件；诊断 checkpoint 写入外部输出目录）：

```bash
python -m Final_Project.train_bc --max-files 1 --max-steps 20 --batch-size 32 --device cpu --diagnostic --data-dir /path/to/human-data --output-dir /path/to/dpickleball-output
```

正式行为克隆需要完整人工数据目录和可写的外部输出目录。它会在该输出目录下建立 checkpoint；默认 actor 只学胜局、value 头全量训练、10% 验证集，并按验证集动作准确率选最优：

```bash
python -m Final_Project.train_bc --epochs 3 --batch-size 256 --device cuda --data-dir /path/to/human-data --output-dir /path/to/dpickleball-output
```

可选开关：`--no-winners-only-actor`（关闭胜局过滤）、`--eval-every N`（验证频率）、`--val-fraction 0.1`、`--no-train-value-heads`。

模型和数据诊断中的 `--data` 需要人工数据目录；结果写入外部输出目录。`--model` 本身使用新建模型，不加载 checkpoint：

```bash
python -m Final_Project.benchmarks --model --data --batch-size 1 --repeats 50 --data-dir /path/to/human-data --output-dir /path/to/dpickleball-output
```

短时间 Unity 采样 smoke test 需要 Unity build，以及外部输出目录 `checkpoints/latest.pt`；采样结果也写入该目录：

```bash
xvfb-run -a -s "-screen 0 320x240x24" python -m Final_Project.collect_rollouts --stage initial --num-envs 1 --collect-seconds 30 --policy-device cpu --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" --output-dir /path/to/dpickleball-output
```

可视化观看两个模型单环境对打需要 Unity build，并要求外部输出目录的 `checkpoints/` 中已有 `bc_final.pt` 和 `latest.pt`（也可把两个参数改为具体 checkpoint 路径）。请在能显示 Unity 窗口的桌面终端运行，不要套 `xvfb-run`：

```bash
python -m Final_Project.watch --left-checkpoint bc_final --right-checkpoint latest --policy-device cpu --action-mode sample --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" --output-dir /path/to/dpickleball-output
```

PPO fake rollout smoke test 不需要人工数据、Unity build 或已有 checkpoint，但仍把诊断产物写到显式指定的仓库外输出目录：

```bash
python -m Final_Project.train_ppo --stage initial --skip-collect --fake-rollout --updates 1 --batch-size 32 --device cpu --output-dir /path/to/dpickleball-output
```

真实 initial PPO 需要 Unity build，以及外部输出目录 `checkpoints/latest.pt`；通常该文件来自正式 BC。带稳定化的命令可重复运行实现断点续跑，每次再练 `--updates` 轮：

```bash
xvfb-run -a -s "-screen 0 320x240x24" python -m Final_Project.train_ppo --stage initial --num-envs 16 --collect-seconds 600 --updates 10 --num-workers 8 --device cuda --policy-device cpu --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" --output-dir /path/to/dpickleball-output
```

模型池 PPO 需要 Unity build、`checkpoints/latest.pt`，以及同一外部输出目录中已有可用的 `model_pool/` 条目；pool 阶段不施加 initial 稳定化：

```bash
xvfb-run -a -s "-screen 0 320x240x24" python -m Final_Project.train_ppo --stage pool --num-envs 16 --collect-seconds 600 --updates 10 --num-workers 4 --device cuda --policy-device cuda --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" --output-dir /path/to/dpickleball-output
```

容量测试需要 Unity build，并要求外部输出目录中存在由 `--capacity-checkpoint` 选择的 checkpoint（下例为 `checkpoints/bc_final.pt`）：

```bash
xvfb-run -a -s "-screen 0 320x240x24" python -m Final_Project.benchmarks --env-capacity --candidates 8 12 16 --collect-seconds 30 --policy-device cpu --capacity-checkpoint bc_final --save-pngs --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" --output-dir /path/to/dpickleball-output
```

## 行为克隆（BC）语义

- **actor 只学胜局**：把每个回合（两次得分之间）按得分方标注赢家；side 0 只在“左侧赢的回合”上训练动作头，side 1 只在“右侧赢的回合”上训练。用逐样本 CE + `action_mask` 实现，未解决的尾段（没有收尾得分）两侧都不学。可用 `--no-winners-only-actor` 关闭。
- **value 头照常全量训练**：两个 value 头在**全部**数据（含输的回合）上训练，目标是 Monte-Carlo 折扣 return（`score_gamma` / `shape_gamma`，在 score/done 边界重置，尾段不完整的样本被 mask 掉）。这样 critic 不会因为只看胜局而退化成“局局都在赢”，也给 PPO 一个尺度正确的初始 critic。
- **验证集与选优**：**按文件**留出约 10%（`bc_val_fraction`，seeded）整段录制做验证集——不是按逐帧样本切分，从而避免“相邻帧 32 堆叠高度重叠”和“同一帧左右两侧”跨越 train/val 造成的泄漏，验证准确率不会偏乐观。每 `bc_eval_every` 步在验证集胜局样本上算动作准确率；`latest.pt` / `bc_final.pt` 取**验证集动作最准**的那一份（最优权重在内存中保留，训练结束回填），并保留每次评估的 checkpoint 以免错过最优。文件数 < 2 或诊断模式 (`--diagnostic`) 跳过验证/选优逻辑。
- 动作头普遍存在 no-op（不动）占绝大多数的失衡，所以推理默认用 `sample` 而非 `argmax`；胜局过滤不改变这一点。

## PPO 训练语义

- `--updates N` 中的 `N` 表示 PPO iteration 数；真实训练时每个 iteration 都会重新采样一次 rollout，然后重新 materialize GAE。
- **帧堆叠边界 = 大局边界,不是小分边界**：32 帧堆叠在**一整局(21 分 / env reset)内保持连续**,只有真正的 env 重置(match reset 或 raw done)才清空堆叠并置 `episode_start`。小分得分**不再**清空堆叠——因为内部发球重置本身就 >32 帧,会自然把上一分的帧冲出窗口;而且这样推理时不依赖"小分信号"。采集、BC、watch 三处一致(每个人工数据文件本身就是一整局)。
- **小分边界仍然是信用/奖励边界**:GAE 的 `score_dones`、dense shape 奖励的重置、BC 的 value 目标和胜局过滤,都仍然从 `reward`(score_event)恢复出小分边界,**不受帧堆叠改动影响**。
- **rollout 数据滚动保留**：每次采集只保留最近 `rollout_keep_runs`（默认 `10`）个 `collect_*` 目录的帧数据（`.npy` + mask 缓存 + PNG），以及 `diagnostics/incomplete_rollouts` 最近 `keep×num_envs` 个尾巴；更旧的**只删数据、保留元信息**（`.json` sidecar 和 `summary.json`），所以总生成帧数仍可统计。训练只用当轮新采的数据，从不回看旧 rollout，删除是安全的。设 `rollout_keep_runs=0` 可关闭、保留全部。
- **checkpoint 滚动保留**：每个正式 PPO iteration 保存后，`checkpoints/` 里只保留最近 `ppo_checkpoint_keep`（默认 `5`）个 `ppo_*_step_*.pt`，删除更旧的。`latest.pt` 和 `bc_final.pt` 永远保留；model pool 另存了对手副本，所以被删的逐轮 step 文件是冗余历史记录。设 `ppo_checkpoint_keep=0` 可关闭。
- score reward 先统一成 `[左侧得分, 右侧得分]` 的 one-hot，再按训练侧转成赢家 `+1`、输家 `-1`。
- **两条流的 done 边界都只用 `score|done`**（不再把“shape 奖励非零”当边界）——因为 shape 奖励已经稠密化，GAE 需要在整个回合内 bootstrap。
- `--fake-rollout`/`--diagnostic` 只写诊断 checkpoint，不更新 `latest.pt`，也不登记进 model pool。
- model pool 只读取新登记且 `pool_eligible=True` 的正式 checkpoint；pool 阶段抽历史对手会排除当前 `latest.pt` 对应的同 step/stage 副本。
- 如果 `latest.pt` 是旧 PPO checkpoint 但 model pool 没有 eligible 条目，真实 PPO 会拒绝继续；此时先正式跑一次 BC 和 initial PPO。

### initial 阶段稳定化（仅 `--stage initial`，`pool` 阶段不施加）

从 BC 这个尖锐起点微调容易一步崩，所以 initial 阶段叠加了一组防崩措施：

- **降学习率 + warmup**：基础 lr 用 `ppo_initial_learning_rate=1e-4`，在前 `ppo_initial_lr_warmup_updates` 个全局 iteration 内从小线性升到基础值。
- **熵退火**：`ent_coef` 在 `ppo_anneal_updates` 个全局 iteration 内从 `ent_coef_start=0.05` 线性降到 `ent_coef_end=0.01`，早期鼓励探索、别让熵塌。
- **KL-to-BC 锚定**：在 loss 里加 `β·KL(π ‖ π_BC)`，把策略拴在原始 BC 附近；`β` 从 `kl_to_bc_coef_start=1.0` 线性降到 `0`。锚点是一份**冻结的** `bc_final.pt`（断点续跑时仍锚向原始 BC，而非已漂移的当前策略）。注意它与熵退火方向相反（熵推向均匀、KL 拉回 BC 的尖峰），靠各自的退火协调。
- **价值头 warmup**：initial 第一次启动时（`value_warmup_done` 持久化，仅一次），冻结 encoder/actor，只用 materialized return 训练两个 critic 头若干步，再重新 materialize，纠正 BC value 头与真实 GAE return 的尺度差。
- **更紧的 KL 早停**：改为 **per-minibatch 且更新前检查**——`approx_kl`（在该 minibatch 上、更新前测得）一超过 `ppo_initial_target_kl=0.02` 就**不再应用这次更新**直接停（严格 trust region，而非更新一次再停）；`update_epochs` 降到 `ppo_initial_update_epochs=2`。materialize 后第一个 minibatch 的 `approx_kl≈0`，所以每个 iteration 至少更新一次。
- **per-stream advantage 归一化**：score 与 shape 的 advantage 各自归一化后再加权相加。

### 断点续跑

每个 iteration 都会保存 checkpoint（含 `extra`：`global_update`、`value_warmup_done`）。重复运行 `--stage initial` 会：加载 `latest.pt`、恢复 optimizer、从持久化的 `global_update` 继续退火/warmup 调度（不会重新 warmup 学习率或重提熵）、且**不会重复**价值头 warmup。所以“多轮 initial 训练”直接重复跑命令即可，调度状态全程一致。
