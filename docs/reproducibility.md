# Reproducibility

The Python package, tests, and competition wrappers are in this repository.
The official competition model is preserved externally and must be placed in
the documented location before inference. Repeating the training process also
requires the original human demonstrations and a compatible Unity build.

## What is included

- the `Final_Project` package and its tests;
- the original `teamX.py` and `teamY.py` competition wrappers;
- selected training figures; and
- Python and Conda package definitions.

The repository does not contain model weights, human demonstration arrays,
full rollout history, metric logs, Unity executables, or the official
competition driver. The official competition model and project-specific
environment downloads are preserved in the
[BallBallYou dPickleBall Resources folder](https://1drv.ms/f/c/f1326f90914f0f6d/IgByYjtghFfBQag6OBY-dzmfATJEVk_JL2TTBuqvcmaFSGo?e=mjGDIw).
The match videos remain on YouTube.

## Software versions

- Python `3.10.12`
- NumPy `1.23.5`
- PyTorch `2.12.1`
- customized `dpickleball-ml-agents` commit
  `633eaf744efbb4b95de03b75315c39ba796e1a7d`

Create the Conda environment with:

```bash
conda env create -f environment.yml
conda activate dpickleball
```

A smaller pip installation can use `python -m pip install -e .`. Add
`.[tools]`, `.[unity]`, or `.[tools,unity]` as needed. Real Unity runs require
the Unity build and the customized ML-Agents checkout.

## External paths

Keep data and run output outside the repository:

| Variable | Purpose |
|---|---|
| `DPICKLEBALL_DATA_DIR` | Human demonstration `.npy` files |
| `DPICKLEBALL_OUTPUT_DIR` | Caches, rollouts, metrics, and checkpoints |
| `DPICKLEBALL_UNITY_PATH` | Unity executable or build directory |

```bash
export DPICKLEBALL_DATA_DIR=/path/to/human-demonstrations
export DPICKLEBALL_OUTPUT_DIR=/path/to/training-outputs
export DPICKLEBALL_UNITY_PATH=/path/to/dpickleball-build
```

Command-line paths take priority over environment variables. The relevant
options are:

| Module | Path options |
|---|---|
| `Final_Project.preprocess` | `--data-dir`, `--output-dir` |
| `Final_Project.train_bc` | `--data-dir`, `--output-dir` |
| `Final_Project.train_ppo` | `--output-dir`, `--unity-env-path` |
| `Final_Project.collect_rollouts` | `--output-dir`, `--unity-env-path` |
| `Final_Project.benchmarks` | all three path options |
| `Final_Project.watch` / `watch_upgrade` | `--output-dir`, `--unity-env-path` |
| `Final_Project.speed_test.speed_test` | `--output-dir`, `--unity-env-path`, `--npz-path` |
| `Final_Project.speed_test.numpy_infer` | `--output-dir`, `--npz-path` |

When `DPICKLEBALL_OUTPUT_DIR` is set, the code places `cache`, `rollouts`,
`diagnostics`, `checkpoints`, `model_pool`, and `metrics` beneath it.

## Checks that need no external assets

```bash
python -B scripts/preflight_check.py .
python -B -m unittest discover -s Final_Project/tests -p "test_*.py" -v
python -B -m Final_Project.train_ppo \
  --stage initial --skip-collect --fake-rollout \
  --updates 1 --batch-size 32 --device cpu \
  --output-dir /tmp/ballballyou-ppo-smoke
```

The last command checks one PPO update with synthetic input. It does not
measure playing strength.

## Behavior cloning

Provide the demonstration directory and a writable output directory. Start
with a small diagnostic:

```bash
python -m Final_Project.train_bc \
  --max-files 1 --max-steps 20 --batch-size 32 \
  --device cpu --diagnostic
```

Without the original demonstrations, behavior cloning cannot be repeated from
the repository alone.

## Unity rollout and PPO

Test one Unity environment before starting parallel collection. Linux servers
need a working display or virtual display. GPU drivers, Unity scheduling,
worker order, sampled actions, and multiprocessing timing can change the
result even when the Python seed is the same.

Historical-opponent training also depends on checkpoints produced by earlier
runs. Those intermediate checkpoints are not included.

## Competition inference

Both original wrappers load the same competition model. Download
`BallBallYou_FinalSubmission/BallBallYou_Weight.pt` from the preserved
resources folder. Verify it while it is still outside the repository:

```bash
python scripts/verify_weights.py /path/to/BallBallYou_dPickleball_Resources
```

Then copy it to `submission/BallBallYou_Weight.pt` for inference.

| File | Bytes | SHA-256 | Purpose |
|---|---:|---|---|
| `submission/BallBallYou_Weight.pt` | `51,690,017` | `2B55283FE7D113E6B1441AFABE47D2BA57F6C385EFFC7DE51BC597EEDE296EA2` | Loaded by `TeamX` and `TeamY` |

The earlier alternative weight is not included and is not required for
competition inference.

Use the original competition driver and compatible Unity build to repeat a
match. The policies sample actions by default, so two runs need not produce
identical rallies.

Competition videos:

- [Champions Battle](https://www.youtube.com/watch?v=uyNEV4GHRZY)
- [2026/04 Competition](https://www.youtube.com/watch?v=z_pYe5nmrhc)
- [SKy Laboratory videos](https://www.youtube.com/@SKy_Laboratory/videos)
