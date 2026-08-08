# Competition submission

`teamX.py` and `teamY.py` are the original BallBallYou files from
`Competition_Group(8)-20260807T131207Z-1-001.zip`. They have not been renamed or
rewritten.

## Files

Both scripts resolve the model path relative to their own location and load
the same file. Model weights are not included in this source
repository.

Download the submitted competition model from the
[BallBallYou dPickleBall Resources folder](https://1drv.ms/f/c/f1326f90914f0f6d/IgByYjtghFfBQag6OBY-dzmfATJEVk_JL2TTBuqvcmaFSGo?e=mjGDIw). From the repository
root, verify the external resource before copying it:

```bash
python scripts/verify_weights.py /path/to/BallBallYou_dPickleball_Resources
```

Then copy `BallBallYou_FinalSubmission/BallBallYou_Weight.pt` from the
downloaded resources to `submission/BallBallYou_Weight.pt` in this checkout.

| File | Bytes | SHA-256 | Notes |
|---|---:|---|---|
| `BallBallYou_Weight.pt` | `51,690,017` | `2B55283FE7D113E6B1441AFABE47D2BA57F6C385EFFC7DE51BC597EEDE296EA2` | Submitted competition model used by `TeamX` and `TeamY` |

The earlier alternative weight is not included and is not needed by either
competition script.

PowerShell can also check it directly:

```powershell
Get-FileHash -Algorithm SHA256 "X:\path\to\BallBallYou_dPickleball_Resources\BallBallYou_FinalSubmission\BallBallYou_Weight.pt"
```

Only load PyTorch model files received from a trusted source.

## Driver interface

The competition driver creates both classes and calls their `policy` methods:

```python
left = TeamX()
right = TeamY()

left_action = left.policy(observation, reward_left)
right_action = right.policy(observation, reward_right)
```

Each call returns a NumPy vector containing three discrete actions. The code
crops and encodes the latest visual frame, keeps a 32-frame history, and
mirrors the right side to the same representation used by the left side. The
`reward` parameter is part of the competition interface; inference itself uses
the image observation.

## Runtime behavior

- Python, NumPy, and PyTorch are required. Development used Python 3.10.12,
  NumPy 1.23.5, and PyTorch 2.12.1.
- Each wrapper starts a private worker process and sends it the newest frame.
  No fixed network port is used.
- Before the first result arrives, the wrapper may return its initial no-op
  action. It then returns the latest completed action.
- If the worker fails, the wrapper attempts inference in the main process. If
  the model cannot load, it keeps the previous action and reports the error.
- `DETERMINISTIC = False` samples each action head. Setting it to `True` uses
  argmax and changes the policy's behavior.
- `FORCE_CPU = True` matches the submitted configuration.

Keep `teamX.py`, `teamY.py`, and the competition model in the same directory.
The `--worker` entry point is used internally by the subprocess and should not
be launched as a player.

The official driver and Unity build are available from the
[dPickleBall project](https://dpickleball.github.io/). The competition video
file from the ZIP is represented here by links in the main README rather than
a copied MP4.
