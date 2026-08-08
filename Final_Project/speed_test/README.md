# speed_test —— 比赛式异步推理测速

本目录用于测量模型在 Unity 实时运行时的预处理和推理延迟，并统计主循环复用上一
步动作的比例。测速驱动采用与比赛程序相同的非阻塞方式：每一侧最多运行一个后台
策略线程；主循环不会等待策略完成。如果新动作尚未生成，就继续使用当前已有动作。

这里实现的是比赛控制方式的测试版本，并非官方比赛驱动的副本。官方比赛驱动和
Unity Build 不在本仓库中。

## 文件

- `team_latest.py`：提供 `policy(observation, reward)` 接口，完成图像裁剪、掩码编码、
  32 帧堆叠和模型推理，并分别记录预处理与推理耗时。
- `speed_test.py`：启动 Unity、异步调用左右两侧策略，并输出动作复用率、延迟分布和
  环境步频。
- `numpy_infer.py`：将兼容的 Final_Project checkpoint 导出为 `.npz`，并提供 NumPy
  前向、数值校验和延迟基准。

NumPy 前向本身只使用 NumPy，不需要 PyTorch，也不使用 GPU。不过，将 `.pt` 导出为
`.npz` 必须使用 PyTorch；`--verify` 和 `--benchmark` 也会运行 PyTorch 模型。当前的
`speed_test.py` 在模块加载和 Torch 侧推理中同样依赖 PyTorch，因此即使两侧都选择
NumPy，使用这个测速入口时仍需安装 PyTorch。

## 权重前置条件

本仓库不包含 `latest.pt`、`bc_final.pt` 或生成的 `.npz` 权重。运行前需要准备一个与
`Final_Project.model.Agent` 兼容的 checkpoint。

当使用 `latest` 默认别名时，程序从下面的位置寻找权重：

```text
OUTPUT_DIR/checkpoints/latest.pt
```

`OUTPUT_DIR` 可由 `DPICKLEBALL_OUTPUT_DIR` 环境变量或命令行参数 `--output-dir` 指定；
未指定时为 `Final_Project/outputs`。默认的 NumPy 权重路径是：

```text
OUTPUT_DIR/speed_test/latest_numpy.npz
```

如果 checkpoint 保存在其他位置，建议明确指定输入和输出路径：

```bash
python -m Final_Project.speed_test.numpy_infer --export \
  --checkpoint "D:/models/final_project_checkpoint.pt" \
  --npz-path "D:/models/final_project_numpy.npz"
```

每次更换 `.pt` checkpoint 后，都应重新导出相应的 `.npz`。

## NumPy 导出、校验与基准

使用外部 checkpoint 和明确的 `.npz` 路径进行导出及数值校验：

```bash
python -m Final_Project.speed_test.numpy_infer --export \
  --checkpoint "D:/models/final_project_checkpoint.pt" \
  --npz-path "D:/models/final_project_numpy.npz"

python -m Final_Project.speed_test.numpy_infer --verify \
  --checkpoint "D:/models/final_project_checkpoint.pt" \
  --npz-path "D:/models/final_project_numpy.npz"
```

`--verify` 比较 NumPy 与 PyTorch 的输出；脚本以最大差值小于 `1e-3` 作为通过条件。

当前 `--benchmark` 的 PyTorch 一侧固定读取
`OUTPUT_DIR/checkpoints/latest.pt`，因此运行基准前应采用标准输出目录布局：

```bash
python -m Final_Project.speed_test.numpy_infer --export --benchmark \
  --output-dir "D:/dpickleball-output"
```

该命令把 PyTorch 设为 1 个线程，并依次测量 NumPy 使用 1、2、4、8 个 BLAS 线程时
的延迟。`set=True` 表示脚本找到了当前 NumPy 所使用的 BLAS 线程设置接口；若显示
`set=False`，线程数可能未按请求生效。

## 运行测速

使用默认布局时，先确保 `OUTPUT_DIR/checkpoints/latest.pt` 存在。若默认 `.npz` 尚未
生成，测速入口会从该 `latest.pt` 自动导出：

```bash
python -m Final_Project.speed_test.speed_test \
  --output-dir "D:/dpickleball-output" \
  --unity-env-path "D:/dpickleball-build/Training/Windows/dp.exe"
```

默认左侧为 NumPy、右侧为 PyTorch，NumPy 使用固定的 4 个 BLAS 线程。下面的命令与
默认后端设置等价，只是把设置显式写出：

```bash
python -m Final_Project.speed_test.speed_test \
  --left-backend numpy --right-backend torch \
  --numpy-threads 4
```

权重也可以使用外部路径：

```bash
python -m Final_Project.speed_test.speed_test \
  --left-backend numpy --right-backend torch \
  --left-checkpoint "D:/models/final_project_checkpoint.pt" \
  --right-checkpoint "D:/models/final_project_checkpoint.pt" \
  --npz-path "D:/models/final_project_numpy.npz" \
  --numpy-threads 4
```

两侧都使用 NumPy 时，仍然默认使用 4 个 BLAS 线程，而不是单线程：

```bash
python -m Final_Project.speed_test.speed_test \
  --left-backend numpy --right-backend numpy \
  --left-checkpoint "D:/models/final_project_checkpoint.pt" \
  --right-checkpoint "D:/models/final_project_checkpoint.pt" \
  --npz-path "D:/models/final_project_numpy.npz" \
  --numpy-threads 4
```

`speed_test.py` 会在创建策略前检查左右 checkpoint 路径是否存在，即使对应侧使用
NumPy 后端也一样。检查通过后，NumPy 侧只从 `--npz-path` 指向的同一个 `.npz` 文件
加载权重，不读取 `--left-checkpoint` 或 `--right-checkpoint` 的内容；PyTorch 侧则
读取其对应的 checkpoint。

### 主要默认值

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--left-backend` | `numpy` | 左侧推理后端 |
| `--right-backend` | `torch` | 右侧推理后端 |
| `--numpy-threads` | `4` | NumPy BLAS 线程数 |
| `--torch-threads` | `2` | PyTorch CPU 线程数；`0` 表示保留运行库默认值 |
| `--device` | `cpu` | 仅影响 PyTorch 后端 |
| `--action-mode` | `sample` | 动作选择方式 |
| `--max-seconds` | `60` | 总运行时长，包含热身；`0` 表示不按时间停止 |
| `--warmup-seconds` | `20` | 开始后不计入统计的时长 |
| `--max-steps` | `0` | 不设置步数上限，由时间控制停止 |
| `--worker-id` | `950` | Unity worker ID |
| `--unity-build-variant` | `Training` | 使用配置中的 Training Build 路径 |

因此，默认运行约 60 秒，其中前 20 秒用于热身，随后统计约 40 秒；默认没有步数上限。
可以按需覆盖这些参数：

```bash
python -m Final_Project.speed_test.speed_test \
  --max-seconds 120 --warmup-seconds 20 --max-steps 0 \
  --action-mode argmax --torch-threads 4
```

## 线程数与参考数据

以下数字来自原开发机器上的一次历史测量，只用于说明不同线程数在当时的相对表现，
不是其他机器上的性能保证：

| NumPy BLAS 线程数 | 当次测量的推理 p50 |
|---:|---:|
| 1 | 约 13 ms |
| 4 | 约 5.5 ms |
| 8 | 约 5.0 ms |

CPU、NumPy/BLAS 版本、系统负载和 Unity 渲染负载都会影响结果。应在目标比赛机器上重新
运行测速，并根据实测结果选择固定线程数。线程设置是尽力调用底层 BLAS 接口；可用
`numpy_infer --benchmark` 输出中的 `set=True/False` 检查当前环境是否支持该设置。

## 结果说明

程序分别输出左右两侧的：

- `reused-previous-action steps = X/Y (Z%)`；
- `policy()` 总延迟的 mean、p50、p95 和 max；
- 预处理与推理各自的 p50；
- 测量窗口内的环境步频与单步时长。

末尾的等级只根据左侧动作复用率计算：

- `OK`：低于 2%；
- `MARGINAL`：大于等于 2% 且低于 20%；
- `SLOW`：大于等于 20%。

这些阈值用于快速比较配置，不代表比赛结果。应同时查看延迟分布、环境单步时长和多次
重复测量的变化。

## 运行环境注意事项

- 在有真实图形桌面的终端中运行，不要使用 `xvfb` 或无显示模式；本测试需要相机图像，
  并设置 `unity_no_graphics=False`。
- 测速前停止训练和其他高负载任务，避免资源竞争改变结果。
- `--device` 只影响 PyTorch 后端；NumPy 后端始终在 CPU 上运行。
- 默认两侧都运行模型，其负载不一定等同于正式比赛机器上的完整负载，应以目标机器实测
  为准。
