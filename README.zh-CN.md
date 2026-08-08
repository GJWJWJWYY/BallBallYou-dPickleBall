# BallBallYou dPickleBall

[English](README.md) | **简体中文**

> BallBallYou — AIT306 2026/04 dPickleBall 冠军

BallBallYou 是我们为 dPickleBall 环境开发的电子匹克球智能体。本仓库包含最终训练代码、比赛实际使用的 `teamX.py` 和 `teamY.py`、正式提交模型的获取说明，以及最终方案形成过程中主要实验的简要记录。

## 比赛视频

- [冠军对决](https://www.youtube.com/watch?v=uyNEV4GHRZY)
- [2026/04 比赛](https://www.youtube.com/watch?v=z_pYe5nmrhc)
- [SKy Laboratory 视频频道](https://www.youtube.com/@SKy_Laboratory/videos)

比赛包中的 `Proof of Operation.mp4` 没有复制到本仓库；以上公开视频记录了相关比赛。

## 最终智能体原理

最终策略采用 IMPALA 风格的卷积 actor-critic，并分三个阶段完成训练：

1. 将每帧 RGB 观测裁剪为 `51 x 131`，再转换为有符号语义掩码。策略网络的输入由 32 帧掩码堆叠构成。右侧画面以及水平移动、旋转动作会进行镜像变换，使两侧智能体共享统一的左侧视角表示。
2. 使用人类示范数据进行行为克隆，初始化策略。三个分类动作头分别预测移动、旋转和挥拍动作；两个独立价值头分别学习得分奖励和更密集的塑形奖励。
3. 通过自博弈继续进行 PPO 训练。训练系统支持历史对手池、最新模型互打、对 BC 策略的临时 KL 约束、价值头预热和帧停顿增强（frame-stutter augmentation）。

比赛封装脚本在子进程中执行推理，并返回最近一次完成的动作。如果工作进程无法启动，则回退到本地推理。比赛接口保持不变：`TeamX/TeamY.policy(observation, reward)`。

早期的 DreamerV3 和 Transformer-PPO 实验见[研发历程](docs/research-journey.md)。

## 仓库结构

```text
BallBallYou-dPickleBall/
|-- Final_Project/          训练、rollout、评估和测试
|-- submission/             比赛脚本和模型放置说明
|-- docs/                   研发历程和复现说明
|-- assets/                 精选训练曲线
|-- scripts/                仓库和权重检查工具
|-- LICENSES/               第三方许可证文本
|-- .github/workflows/      持续集成配置
|-- environment.yml         Conda 环境
`-- pyproject.toml          Python 包元数据
```

## 安装

开发环境使用 Python 3.10.12、NumPy 1.23.5 和 PyTorch 2.12.1。推荐使用以下方式创建环境：

```bash
conda env create -f environment.yml
conda activate dpickleball
```

也可以使用 pip 安装：

```bash
python -m pip install -e .
```

可选的本地工具和 Unity 支持可分别通过 `python -m pip install -e ".[tools]"`、`python -m pip install -e ".[unity]"` 或 `python -m pip install -e ".[tools,unity]"` 安装。

与 Unity 交互还需要定制版 [`dpickleball-ml-agents`](https://github.com/dPickleBall/dpickleball-ml-agents)，固定 commit 为 `633eaf744efbb4b95de03b75315c39ba796e1a7d`。Unity build 不包含在本仓库中。

## 已封存的环境资源

dPickleBall 的初始比赛环境源码、定制 ML-Agents fork、Unity build 和 BallBallYou 正式提交包已经镜像到
[BallBallYou dPickleBall Resources 文件夹](https://1drv.ms/f/c/f1326f90914f0f6d/IgByYjtghFfBQag6OBY-dzmfATJEVk_JL2TTBuqvcmaFSGo?e=mjGDIw)，
用于封存比赛方从外部发布的资源；该文件夹不是本仓库 BallBallYou 项目源码的副本。

| 资源 | 已封存版本 |
|---|---|
| `dPickleBallEnv-main.zip` | 原先已有的官方环境源码，commit `59dceb28eba26ac224c2fd456bc64616a9169bdc` |
| `BallBallYou_FinalSubmission/` | 原先已有的正式提交比赛脚本、正式提交模型和证明视频 |
| `dpickleball-ml-agents-633eaf744efbb4b95de03b75315c39ba796e1a7d.zip` | 本次补充的定制 ML-Agents 源码，版本 `1.2.0.dev0`；SHA-256 `629FAEAB6DB8ED858B2D4998B4F0367DE83928403393A511960889137877C1CE` |
| `dPickleBall BuildFiless.zip` | 本次补充的 Windows、Linux、macOS 比赛与训练 build；SHA-256 `35669B416E29B5DAABD0787DB10F071D8F88164E86DF004804533DD92B0734EA` |

无需 clone ML-Agents 仓库；解压源码 ZIP 后，先安装两个本地包，再安装本项目：

```bash
conda create -n dpickleball pip python=3.10.12
conda activate dpickleball
python -m pip install -e /path/to/dpickleball-ml-agents-633eaf744efbb4b95de03b75315c39ba796e1a7d/ml-agents-envs
python -m pip install -e /path/to/dpickleball-ml-agents-633eaf744efbb4b95de03b75315c39ba796e1a7d/ml-agents
python -m pip install -e ".[tools]"
```

本地源码安装不要使用 `.[unity]`，因为该可选依赖会从 GitHub 获取 fork。解压 build 后，将项目指向对应平台的可执行文件。例如 Linux：

```bash
chmod +x "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64"
export DPICKLEBALL_UNITY_PATH="/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64"
```

Windows 使用 `Training/Windows/dp.exe`，macOS 使用 `Training/Mac/Mac.app`；
`Competition/` 下的平台结构相同。

资源包保存了比赛初始环境源码、定制 ML-Agents、Unity build 和正式提交模型，但它不是 Python wheelhouse。完全断网安装仍需准备兼容的 Python 包文件；精确重训还需要原始人类示范数据和历史训练 checkpoint，这些不在共享目录中。

## 测试

安装前检查仓库内容：

```bash
python -B scripts/preflight_check.py .
```

运行单元测试：

```bash
python -B -m unittest discover -s Final_Project/tests -p "test_*.py" -v
```

以下命令不需要 Unity 或训练数据，可使用合成 rollout 检查一次 PPO 更新：

```bash
python -B -m Final_Project.train_ppo \
  --stage initial --skip-collect --fake-rollout \
  --updates 1 --batch-size 32 --device cpu \
  --output-dir /tmp/ballballyou-ppo-smoke
```

在 Windows 上，可将 `--output-dir` 设置为 `$env:TEMP\ballballyou-ppo-smoke` 等临时目录。

## 数据、输出和 Unity 路径

人类示范数据、训练输出和 Unity build 应放在 Git 仓库之外：

```bash
export DPICKLEBALL_DATA_DIR=/path/to/human-demonstrations
export DPICKLEBALL_OUTPUT_DIR=/path/to/training-outputs
export DPICKLEBALL_UNITY_PATH="/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64"
```

在 PowerShell 中可使用 `$env:DPICKLEBALL_DATA_DIR = '...'` 设置相同的环境变量。相应命令也支持 `--data-dir`、`--output-dir` 和 `--unity-env-path` 参数。

行为克隆：

```bash
# Small diagnostic
python -m Final_Project.train_bc \
  --max-files 1 --max-steps 20 --batch-size 32 \
  --device cpu --diagnostic

# Full run
python -m Final_Project.train_bc --epochs 3 --batch-size 256 --device cuda
```

PPO 训练：

```bash
# Initial PPO
python -m Final_Project.train_ppo \
  --stage initial --num-envs 16 --collect-seconds 600 \
  --updates 10 --num-workers 8 --device cuda --policy-device cpu

# Historical opponent pool
python -m Final_Project.train_ppo \
  --stage pool --num-envs 16 --collect-seconds 600 \
  --updates 10 --num-workers 4 --device cuda --policy-device cuda
```

观看可视化比赛：

```bash
python -m Final_Project.watch \
  --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" \
  --left-checkpoint bc_final --right-checkpoint latest \
  --policy-device cpu --action-mode sample
```

Linux 无头环境中的 Unity 运行需要可用的虚拟显示服务，例如 `xvfb-run`。硬件、进程时序和随机种子都可能影响训练及采样比赛的结果。

## 比赛文件和权重

`submission/teamX.py` 和 `submission/teamY.py` 是 `Competition_Group(8)-20260807T131207Z-1-001.zip` 中未经修改的原始 Python 文件。两个脚本都会加载同目录下的同一份文件：`submission/BallBallYou_Weight.pt`。

本源码仓库不包含模型权重。请从
[BallBallYou dPickleBall Resources 文件夹](https://1drv.ms/f/c/f1326f90914f0f6d/IgByYjtghFfBQag6OBY-dzmfATJEVk_JL2TTBuqvcmaFSGo?e=mjGDIw)
下载正式提交模型。复制进仓库前，先直接校验外部资源目录：

```bash
python scripts/verify_weights.py /path/to/BallBallYou_dPickleball_Resources
```

校验通过后，再将 `BallBallYou_FinalSubmission/BallBallYou_Weight.pt`
复制到本仓库的 `submission/BallBallYou_Weight.pt`。

| 必需的目标文件 | 字节数 | SHA-256 | 是否由比赛脚本使用 |
|---|---:|---|---|
| `submission/BallBallYou_Weight.pt` | `51,690,017` | `2B55283FE7D113E6B1441AFABE47D2BA57F6C385EFFC7DE51BC597EEDE296EA2` | 是，两个脚本共同使用 |

早期备选权重不在本仓库中，也不是任何比赛脚本所必需的。

只应加载来源可信的 PyTorch 模型文件。

## 许可证

BallBallYou 代码采用 MIT License。PPO 和 IMPALA-CNN 的部分实现参考了 CleanRL 与 AIcrowd Procgen starter kit。详细归属见 [LICENSE](LICENSE)、[NOTICE.md](NOTICE.md) 和 [`LICENSES/`](LICENSES/)。

训练复现的范围与限制见[复现说明](docs/reproducibility.md)。
