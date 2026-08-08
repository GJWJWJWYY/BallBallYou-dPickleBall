# BallBallYou dPickleBall

**English** | [简体中文](README.zh-CN.md)

> BallBallYou — AIT306 2026/04 dPickleBall Champion

BallBallYou is our electronic pickleball agent for the dPickleBall environment.
This repository contains the final training code, the exact `teamX.py` and
`teamY.py` files used for competition, instructions for obtaining the submitted
competition model, and a short record of the experiments that led to the final
design.

## Competition videos

- [Champions Battle](https://www.youtube.com/watch?v=uyNEV4GHRZY)
- [2026/04 Competition](https://www.youtube.com/watch?v=z_pYe5nmrhc)
- [SKy Laboratory videos](https://www.youtube.com/@SKy_Laboratory/videos)

The `Proof of Operation.mp4` file from the competition package is not copied
here; the hosted videos above are the public record of the matches.

## How the final agent works

The final policy uses an IMPALA-style convolutional actor-critic and was trained
in three stages:

1. Each RGB observation is cropped to `51 x 131` and converted to a signed
   semantic mask. The policy receives a stack of 32 masks. Right-side images
   and horizontal/rotation actions are mirrored so both players share one
   left-side representation.
2. Behavior cloning initializes the policy from human demonstrations. Three
   categorical heads predict movement, rotation, and swing actions. Separate
   value heads learn the score reward and the denser shaping reward.
3. PPO continues training through self-play. The training loop supports a
   historical opponent pool, latest-vs-latest matches, a temporary KL anchor to
   the BC policy, value warm-up, and frame-stutter augmentation.

The competition wrappers run inference in child processes and return the most
recent completed action. If a worker cannot start, they fall back to local
inference. Their interface is unchanged:
`TeamX/TeamY.policy(observation, reward)`.

The earlier DreamerV3 and Transformer-PPO experiments are described in
[Research journey](docs/research-journey.md).

## Repository layout

```text
BallBallYou-dPickleBall/
|-- Final_Project/          training, rollout, evaluation, and tests
|-- submission/             competition scripts and model placement guide
|-- docs/                   research history and reproduction notes
|-- assets/                 selected training curves
|-- scripts/                repository and weight checks
|-- LICENSES/               third-party license text
|-- .github/workflows/      continuous integration
|-- environment.yml         Conda environment
`-- pyproject.toml          Python package metadata
```

## Installation

The development environment used Python 3.10.12, NumPy 1.23.5, and PyTorch
2.12.1. The quickest way to recreate it is:

```bash
conda env create -f environment.yml
conda activate dpickleball
```

For a pip installation:

```bash
python -m pip install -e .
```

Optional local tools and Unity support can be installed with
`python -m pip install -e ".[tools]"`,
`python -m pip install -e ".[unity]"`, or
`python -m pip install -e ".[tools,unity]"`.

Unity interaction also requires the customized
[`dpickleball-ml-agents`](https://github.com/dPickleBall/dpickleball-ml-agents)
at commit `633eaf744efbb4b95de03b75315c39ba796e1a7d`. The Unity build is not stored
in this repository.

## Preserved environment bundle

The original competition environment source, customized ML-Agents fork, Unity
builds, and BallBallYou submitted competition package are mirrored in the
[BallBallYou dPickleBall Resources folder](https://1drv.ms/f/c/f1326f90914f0f6d/IgByYjtghFfBQag6OBY-dzmfATJEVk_JL2TTBuqvcmaFSGo?e=mjGDIw).
This folder preserves the externally distributed competition resources; it is
not a copy of this repository's BallBallYou project source.

| Resource | Preserved version |
|---|---|
| `dPickleBallEnv-main.zip` | Existing official environment source at commit `59dceb28eba26ac224c2fd456bc64616a9169bdc` |
| `BallBallYou_FinalSubmission/` | Existing submitted competition scripts, submitted model, and proof video |
| `dpickleball-ml-agents-633eaf744efbb4b95de03b75315c39ba796e1a7d.zip` | Added customized ML-Agents source, version `1.2.0.dev0`; SHA-256 `629FAEAB6DB8ED858B2D4998B4F0367DE83928403393A511960889137877C1CE` |
| `dPickleBall BuildFiless.zip` | Added competition and training builds for Windows, Linux, and macOS; SHA-256 `35669B416E29B5DAABD0787DB10F071D8F88164E86DF004804533DD92B0734EA` |

To install without cloning the ML-Agents repository, extract its ZIP and
install the two local packages before this project:

```bash
conda create -n dpickleball pip python=3.10.12
conda activate dpickleball
python -m pip install -e /path/to/dpickleball-ml-agents-633eaf744efbb4b95de03b75315c39ba796e1a7d/ml-agents-envs
python -m pip install -e /path/to/dpickleball-ml-agents-633eaf744efbb4b95de03b75315c39ba796e1a7d/ml-agents
python -m pip install -e ".[tools]"
```

Do not use `.[unity]` for this local-source setup because that optional group
fetches the fork from GitHub. After extracting the build archive, point the
project to the appropriate executable. For example, on Linux:

```bash
chmod +x "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64"
export DPICKLEBALL_UNITY_PATH="/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64"
```

Use `Training/Windows/dp.exe` on Windows or `Training/Mac/Mac.app` on macOS.
The `Competition/` builds have the same platform layout.

The bundle preserves the competition starter source, customized ML-Agents
fork, Unity builds, and submitted model. It is not a Python wheelhouse: a
completely disconnected installation still needs compatible Python package
files. Exact retraining also needs the original human demonstrations and
historical training checkpoints, which are not part of the shared folder.

## Tests

Check the repository before installing it:

```bash
python -B scripts/preflight_check.py .
```

Run the unit tests:

```bash
python -B -m unittest discover -s Final_Project/tests -p "test_*.py" -v
```

A short synthetic PPO update checks the training path without Unity or data:

```bash
python -B -m Final_Project.train_ppo \
  --stage initial --skip-collect --fake-rollout \
  --updates 1 --batch-size 32 --device cpu \
  --output-dir /tmp/ballballyou-ppo-smoke
```

On Windows, use a directory such as
`$env:TEMP\ballballyou-ppo-smoke` for `--output-dir`.

## Data, output, and Unity paths

Human demonstrations, training output, and Unity builds should live outside
the Git checkout:

```bash
export DPICKLEBALL_DATA_DIR=/path/to/human-demonstrations
export DPICKLEBALL_OUTPUT_DIR=/path/to/training-outputs
export DPICKLEBALL_UNITY_PATH="/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64"
```

In PowerShell, set the same variables with
`$env:DPICKLEBALL_DATA_DIR = '...'`. The main commands also accept
`--data-dir`, `--output-dir`, and `--unity-env-path` where applicable.

Behavior cloning:

```bash
# Small diagnostic
python -m Final_Project.train_bc \
  --max-files 1 --max-steps 20 --batch-size 32 \
  --device cpu --diagnostic

# Full run
python -m Final_Project.train_bc --epochs 3 --batch-size 256 --device cuda
```

PPO training:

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

Watch a visible match:

```bash
python -m Final_Project.watch \
  --unity-env-path "/path/to/dPickleball BuildFiles/Training/Linux/dp.x86_64" \
  --left-checkpoint bc_final --right-checkpoint latest \
  --policy-device cpu --action-mode sample
```

Headless Linux Unity runs need a working virtual display, such as `xvfb-run`.
Training and sampled matches can vary with hardware, process timing, and random
seeds.

## Competition files and weights

`submission/teamX.py` and `submission/teamY.py` are the unmodified Python files
from `Competition_Group(8)-20260807T131207Z-1-001.zip`. Both scripts load the
same neighboring file, `submission/BallBallYou_Weight.pt`.

Model weights are not included in this source repository. Download the
submitted competition model from the
[BallBallYou dPickleBall Resources folder](https://1drv.ms/f/c/f1326f90914f0f6d/IgByYjtghFfBQag6OBY-dzmfATJEVk_JL2TTBuqvcmaFSGo?e=mjGDIw).
Verify the downloaded resource before copying it into the checkout:

```bash
python scripts/verify_weights.py /path/to/BallBallYou_dPickleball_Resources
```

Then copy `BallBallYou_FinalSubmission/BallBallYou_Weight.pt` to
`submission/BallBallYou_Weight.pt`.

| Required destination | Bytes | SHA-256 | Used by the competition scripts |
|---|---:|---|---|
| `submission/BallBallYou_Weight.pt` | `51,690,017` | `2B55283FE7D113E6B1441AFABE47D2BA57F6C385EFFC7DE51BC597EEDE296EA2` | Yes, by both scripts |

The earlier alternative weight is not included and is not required by either
competition script.

PyTorch model files should only be loaded from a trusted source.

## License

BallBallYou code is released under the MIT License. Parts of the PPO and
IMPALA-CNN implementation draw from CleanRL and the AIcrowd Procgen starter
kit. See [LICENSE](LICENSE), [NOTICE.md](NOTICE.md), and
[`LICENSES/`](LICENSES/) for details.

For the limits of training reproduction, see
[Reproducibility](docs/reproducibility.md).
