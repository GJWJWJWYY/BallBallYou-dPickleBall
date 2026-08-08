"""Pure-NumPy, fixed-thread inference for the Final_Project model.

Why: torch inference brings many uncontrollable factors at competition time (intra-op thread
pools, GPU/render contention, scheduling jitter). This module re-implements the EXACT forward
pass (IMPALA conv stack + two-head FC) in plain NumPy and pins BLAS to an explicit thread count,
so latency is controlled and self-contained -- no torch or GPU.

Workflow:
  1. Export the current latest.pt weights to a NumPy .npz (under the configured output root):
         python -m Final_Project.speed_test.numpy_infer --export
  2. Verify the NumPy forward matches torch numerically:
         python -m Final_Project.speed_test.numpy_infer --verify
  3. Compare fixed-thread latency:
         python -m Final_Project.speed_test.numpy_infer --benchmark

The speed test (speed_test.py) can then drive either side with --left-backend/--right-backend.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import sys
from collections import deque
from pathlib import Path
from typing import Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from Final_Project.config import (
    Config,
    add_path_arguments,
    make_config,
    path_overrides_from_args,
    resolve_path,
)
from Final_Project.preprocess import action_from_canonical, canonicalize_mask_code, code_to_float


DEFAULT_NPZ_NAME = "latest_numpy.npz"


def default_npz_path(config: Config | None = None) -> Path:
    """Return the generated NumPy-weight path outside the source package."""

    config = config or make_config()
    return resolve_path(config.output_dir) / "speed_test" / DEFAULT_NPZ_NAME


def set_blas_threads(n: int) -> bool:
    """Best-effort: pin NumPy's BLAS (OpenBLAS here) to exactly ``n`` threads at runtime so the
    forward latency is deterministic (a FIXED thread count, no adaptive heuristics, no GPU).
    n=1 is maximally controlled but slowest; the model's first full-resolution conv needs a few
    threads to fit a real-time budget. Returns True if a setter symbol was found and called."""
    candidates = ["libopenblas64_.so.0", "libopenblas64_.so", "libopenblas.so.0", "libopenblas.so"]
    np_dir = Path(np.__file__).resolve().parent
    for pat in (
        "/usr/local/lib/libopenblas*.so*",
        str(np_dir / ".libs" / "*openblas*"),
        str(np_dir.parent / "numpy.libs" / "*openblas*"),
    ):
        candidates += glob.glob(pat)
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        for sym in (
            "openblas_set_num_threads64_",
            "openblas_set_num_threads",
            "goto_set_num_threads64_",
            "goto_set_num_threads",
        ):
            fn = getattr(lib, sym, None)
            if fn is None:
                continue
            try:
                fn(ctypes.c_int(int(n)))
                return True
            except Exception:
                continue
    return False


# --- bare forward ops (single sample [C,H,W], matching torch Conv2d/MaxPool2d/Linear exactly) ---


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1, pad: int = 1) -> np.ndarray:
    # x:[Cin,H,W]  w:[Cout,Cin,kh,kw]  b:[Cout] -> [Cout,Hout,Wout] (cross-correlation, like torch)
    Cin, H, W = x.shape
    Cout, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    Hout = (H + 2 * pad - kh) // stride + 1
    Wout = (W + 2 * pad - kw) // stride + 1
    cols = np.empty((Cin, kh, kw, Hout, Wout), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, i, j] = xp[:, i : i + stride * Hout : stride, j : j + stride * Wout : stride][:, :Hout, :Wout]
    cols = cols.reshape(Cin * kh * kw, Hout * Wout)
    out = w.reshape(Cout, Cin * kh * kw) @ cols + b[:, None]
    return out.reshape(Cout, Hout, Wout)


def _maxpool2d(x: np.ndarray, k: int = 3, stride: int = 2, pad: int = 1) -> np.ndarray:
    C, H, W = x.shape
    xp = np.full((C, H + 2 * pad, W + 2 * pad), -np.inf, dtype=x.dtype)
    xp[:, pad : pad + H, pad : pad + W] = x
    Hout = (H + 2 * pad - k) // stride + 1
    Wout = (W + 2 * pad - k) // stride + 1
    out = np.full((C, Hout, Wout), -np.inf, dtype=x.dtype)
    for i in range(k):
        for j in range(k):
            sub = xp[:, i : i + stride * Hout : stride, j : j + stride * Wout : stride][:, :Hout, :Wout]
            np.maximum(out, sub, out=out)
    return out


class NumpyAgent:
    """Loads the exported .npz weights and runs the exact forward in pure NumPy."""

    def __init__(self, npz_path: Path | str | None = None, blas_threads: int = 4) -> None:
        npz_path = Path(npz_path) if npz_path is not None else default_npz_path()
        if not npz_path.exists():
            raise FileNotFoundError(
                f"NumPy weights not found: {npz_path}\n"
                "Export them first: python -m Final_Project.speed_test.numpy_infer --export"
            )
        with np.load(npz_path) as data:
            self.W = {k: np.ascontiguousarray(data[k], dtype=np.float32) for k in data.files}
        self.num_seq = len(
            [k for k in self.W if k.startswith("encoder.conv.") and k.endswith(".conv.weight")]
        )
        # Fixed BLAS thread count (deterministic). 0 = leave it untouched.
        self.blas_threads = int(blas_threads)
        self.blas_set = set_blas_threads(self.blas_threads) if self.blas_threads > 0 else False

    def _convseq(self, x: np.ndarray, s: int) -> np.ndarray:
        p = f"encoder.conv.{s}"
        x = _conv2d(x, self.W[f"{p}.conv.weight"], self.W[f"{p}.conv.bias"])
        x = _maxpool2d(x)
        for r in ("res0", "res1"):  # ResidualBlock: out = x + conv1(relu(conv0(relu(x))))
            res = x
            h = _conv2d(_relu(x), self.W[f"{p}.{r}.conv0.weight"], self.W[f"{p}.{r}.conv0.bias"])
            h = _conv2d(_relu(h), self.W[f"{p}.{r}.conv1.weight"], self.W[f"{p}.{r}.conv1.bias"])
            x = h + res
        return x

    def features(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for s in range(self.num_seq):
            x = self._convseq(x, s)
        x = _relu(x.reshape(-1))  # Flatten (C,H,W row-major) then ReLU, as in encoder.fc
        x = self.W["encoder.fc.2.weight"] @ x + self.W["encoder.fc.2.bias"]
        return _relu(x)  # [hidden]

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, float, float]:
        feat = self.features(obs)
        logits = np.stack(
            [self.W[f"actor.{h}.weight"] @ feat + self.W[f"actor.{h}.bias"] for h in range(3)], axis=0
        )  # [3 heads, 3 classes]
        score = float(self.W["score_critic.weight"] @ feat + self.W["score_critic.bias"])
        shape = float(self.W["shape_critic.weight"] @ feat + self.W["shape_critic.bias"])
        return logits, score, shape

    @staticmethod
    def sample(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.empty(3, dtype=np.int64)
        for h in range(3):
            z = logits[h] - logits[h].max()
            e = np.exp(z)
            out[h] = int(rng.choice(3, p=e / e.sum()))
        return out


class NumpyRunner:
    """Drop-in for PolicyRunner: same frame-stacking + per-side mirroring, NumPy forward."""

    def __init__(
        self,
        config: Config,
        npz_path: Path | str | None = None,
        side_id: int = 0,
        blas_threads: int = 4,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.side_id = int(side_id)
        self.agent = NumpyAgent(
            npz_path if npz_path is not None else default_npz_path(config),
            blas_threads=blas_threads,
        )
        self.frames: deque[np.ndarray] = deque(maxlen=config.stack_size)
        self.rng = np.random.default_rng((config.seed if seed is None else seed) + self.side_id)

    def reset(self) -> None:
        self.frames.clear()

    def _obs_stack_from_mask_code(self, mask_code: np.ndarray) -> np.ndarray:
        code = canonicalize_mask_code(mask_code, self.side_id)
        self.frames.append(code)
        frames = list(self.frames)
        if len(frames) < self.config.stack_size:
            frames = [frames[0]] * (self.config.stack_size - len(frames)) + frames
        return code_to_float(np.stack(frames, axis=0)).astype(np.float32, copy=False)

    def act_from_mask_code(self, mask_code: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        obs = self._obs_stack_from_mask_code(mask_code)
        logits, score, shape = self.agent.forward(obs)
        if self.config.action_mode == "argmax":
            canonical = logits.argmax(axis=-1).astype(np.int64)
        else:
            canonical = self.agent.sample(logits, self.rng)
        env_action = action_from_canonical(canonical, self.side_id).astype(np.int32)
        return env_action, canonical.astype(np.int16), 0.0, float(score), float(shape)


def export_checkpoint_to_npz(
    checkpoint_path: Path | str | None = None,
    npz_path: Path | str | None = None,
    config: Config | None = None,
) -> Tuple[Path, int, str]:
    import torch

    config = config or make_config()
    npz_path = Path(npz_path) if npz_path is not None else default_npz_path(config)
    if checkpoint_path is None:
        from Final_Project.policy_pool import latest_checkpoint_path

        checkpoint_path = latest_checkpoint_path(config)
    checkpoint_path = resolve_path(checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt["model_state"]
    arrays = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in state.items()}
    Path(npz_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(npz_path, **arrays)
    return Path(npz_path), int(ckpt.get("step", 0)), str(ckpt.get("stage", "?"))


def ensure_npz(npz_path: Path | str | None = None, config: Config | None = None) -> Path:
    config = config or make_config()
    npz_path = Path(npz_path) if npz_path is not None else default_npz_path(config)
    if not npz_path.exists():
        path, step, stage = export_checkpoint_to_npz(npz_path=npz_path, config=config)
        print(f"[numpy_infer] auto-exported {path} (step={step} stage={stage})", flush=True)
    return npz_path


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(parser)
    parser.add_argument("--export", action="store_true", help="Export latest.pt -> latest_numpy.npz")
    parser.add_argument("--verify", action="store_true", help="Compare NumPy forward vs torch.")
    parser.add_argument("--benchmark", action="store_true", help="Fixed-thread latency: NumPy vs torch.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Source checkpoint (default latest.pt).")
    parser.add_argument(
        "--npz-path",
        type=str,
        default=None,
        help="Generated NumPy weights (default: OUTPUT_DIR/speed_test/latest_numpy.npz).",
    )
    args = parser.parse_args()
    config = make_config(**path_overrides_from_args(args))
    npz_path = resolve_path(args.npz_path) if args.npz_path else default_npz_path(config)

    if args.export or not npz_path.exists():
        path, step, stage = export_checkpoint_to_npz(args.checkpoint, npz_path=npz_path, config=config)
        print(f"[numpy_infer] exported {path} (step={step} stage={stage})", flush=True)

    if args.verify:
        import torch
        from Final_Project.model import Agent
        from Final_Project.policy_pool import latest_checkpoint_path, load_checkpoint

        agent = Agent(
            input_shape=(config.stack_size, config.frame_height, config.frame_width),
            impala_channels=config.impala_channels,
            hidden_dim=config.hidden_dim,
        )
        load_checkpoint(args.checkpoint or latest_checkpoint_path(config), agent, device="cpu")
        agent.eval()
        npa = NumpyAgent(npz_path)
        rng = np.random.default_rng(0)
        max_logit = max_val = 0.0
        for _ in range(20):
            obs = rng.standard_normal((config.stack_size, config.frame_height, config.frame_width)).astype(np.float32)
            with torch.inference_mode():
                out = agent.forward(torch.from_numpy(obs)[None])
            t_logits = out["logits"][0].numpy()
            t_score = float(out["score_value"][0]); t_shape = float(out["shape_value"][0])
            n_logits, n_score, n_shape = npa.forward(obs)
            max_logit = max(max_logit, float(np.abs(t_logits - n_logits).max()))
            max_val = max(max_val, abs(t_score - n_score), abs(t_shape - n_shape))
        print(f"[numpy_infer] verify: max|Δlogits|={max_logit:.2e}  max|Δvalue|={max_val:.2e}")
        print("[numpy_infer] PASS" if max_logit < 1e-3 and max_val < 1e-3 else "[numpy_infer] FAIL (diff too large)")

    if args.benchmark:
        import time
        import torch
        from Final_Project.model import Agent
        from Final_Project.policy_pool import latest_checkpoint_path, load_checkpoint

        torch.set_num_threads(1)
        agent = Agent(
            input_shape=(config.stack_size, config.frame_height, config.frame_width),
            impala_channels=config.impala_channels,
            hidden_dim=config.hidden_dim,
        )
        load_checkpoint(latest_checkpoint_path(config), agent, device="cpu")
        agent.eval()
        npa = NumpyAgent(npz_path, blas_threads=0)  # we vary threads explicitly below
        obs = np.random.default_rng(0).standard_normal(
            (config.stack_size, config.frame_height, config.frame_width)
        ).astype(np.float32)
        tobs = torch.from_numpy(obs)[None]

        def bench(fn, n=300, warm=30):
            for _ in range(warm):
                fn()
            t = []
            for _ in range(n):
                a = time.perf_counter(); fn(); t.append(time.perf_counter() - a)
            t = np.asarray(t) * 1000
            return f"p50={np.percentile(t,50):.2f} p95={np.percentile(t,95):.2f} mean={t.mean():.2f} max={t.max():.2f}"

        with torch.inference_mode():
            print("[numpy_infer] torch(1-thread):", bench(lambda: agent.forward(tobs)))
        for nt in (1, 2, 4, 8):
            ok = set_blas_threads(nt)
            print(f"[numpy_infer] numpy({nt}-thread, set={ok}):", bench(lambda: npa.forward(obs)))


if __name__ == "__main__":
    _cli()
