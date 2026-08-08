"""Final submission -- RIGHT paddle (TeamY / env.agents[1]), subprocess inference with fallback.

FAST path (default): inference runs in a PRIVATE CHILD PROCESS, so the competition driver's
per-step thread never waits on our compute -- policy() ships the newest frame to the child and
instantly returns the latest completed action (~0.4ms). Measured in the real build: every frame
gets a fresh inference (vs ~42% stale actions for in-process inference).

FALLBACK (automatic, prints a terminal warning): if the child cannot start (spawn blocked, torch
missing in child, ready-timeout) or dies mid-match (pipe broken), TeamX degrades to plain
in-process synchronous inference -- the "simple" behavior: slower, but the match always goes on.
Worst case == the original simple submission; never worse.

Cross-platform (Windows + Linux) and self-releasing:
- Child is launched with subprocess.Popen([sys.executable, THIS_FILE, "--worker", ...]): it runs
  THIS file as its own __main__ and never re-executes the guard-less Competition.py (which
  multiprocessing spawn would do -> process bomb on both OSes).
- Length-framed binary over stdin/stdout pipes: no sockets/ports, no Windows firewall prompts,
  no CRLF issues; two teams can both use this pattern in one match without any collision.
- Auto release: on any parent exit (normal, exception, Ctrl+C, even kill -9) the child sees EOF on
  its stdin and exits itself; an atexit hook additionally closes/terminates/kills and reaps it.

Imports: stdlib + numpy in this (driver) process; torch only inside the child (or lazily, only if
the fallback triggers). Both numpy and torch ship with the official README `dpickleball`
environment (torch is an ml-agents dependency) -- nothing extra to install.
"""
import atexit
import struct
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

# ============================== switches ==============================
SIDE_ID = 1            # 1 = right paddle (TeamY). Do not change in this file.
DETERMINISTIC = False  # False = sample actions (training-faithful, default); True = argmax.
FORCE_CPU = True       # True = infer on CPU (recommended: the GPU is busy rendering the game,
                       # and CPU@4threads measured ~5ms/frame). False = CUDA when available.
CHILD_TORCH_THREADS = 4      # torch threads INSIDE the child process (private; the in-process
                             # fallback deliberately does NOT set threads -- shared process).
WORKER_READY_TIMEOUT = 90.0  # seconds to wait for the child to load+warm up before falling back
# ======================================================================

_THIS_FILE = Path(__file__).resolve()
_MODEL_PATH = _THIS_FILE.parent / "BallBallYou_Weight.pt"

STACK_SIZE = 32
FRAME_H, FRAME_W = 51, 131
CROP_BOX = (18, 25, 149, 76)  # (x1, y1, x2, y2) -> 51x131 crop
SIGNED_CODE_TO_VALUE = 0.5
BACKGROUND_COLORS = (
    (144, 220, 254), (64, 111, 190), (255, 255, 255),
    (205, 217, 246), (210, 232, 255), (184, 210, 248),
)
BACKGROUND_TOLERANCE = 5

_HDR = struct.Struct("<III")  # (marker, payload length, frame counter)


# ------------------------------------------------------------------- preprocessing (numpy only)
def obs_to_rgb_uint8(obs):
    arr = np.asarray(obs)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.size and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Unsupported observation shape: {arr.shape}")
    return arr


def crop_rgb(obs):
    image = obs_to_rgb_uint8(obs)
    if image.shape[:2] == (FRAME_H, FRAME_W):
        return image.copy()
    x1, y1, x2, y2 = CROP_BOX
    cropped = image[y1:y2, x1:x2]
    if cropped.shape[:2] != (FRAME_H, FRAME_W):
        raise ValueError(f"Crop must produce {FRAME_H}x{FRAME_W}, got {cropped.shape}")
    return cropped.copy()


def _color_range_mask(image_rgb, colors_rgb, tolerance):
    image_i16 = image_rgb.astype(np.int16)
    palette = np.array(list(colors_rgb), dtype=np.int16)
    diff = np.abs(image_i16[:, :, None, :] - palette[None, None, :, :])
    return (diff <= int(tolerance)).all(axis=-1).any(axis=-1)


def signed_mask_code(frame_rgb):
    frame = crop_rgb(frame_rgb)
    r = frame[..., 0].astype(np.int16)
    g = frame[..., 1].astype(np.int16)
    b = frame[..., 2].astype(np.int16)
    foreground = ~_color_range_mask(frame, BACKGROUND_COLORS, BACKGROUND_TOLERANCE)
    ball = foreground & (r >= 170) & (g >= 190) & (b <= 150) & (g >= r - 20)
    trail = foreground & ~ball & (g >= 220) & (b >= 150) & (r <= 230)
    racket_union = foreground & ~(ball | trail)
    handle_color = (
        (r <= 60) & (g >= 70) & (g <= 150) & (b >= 50) & (b <= 135)
        & (g >= r + 35) & (b >= r + 30) & (np.abs(g - b) <= 55)
    )
    handle = racket_union & handle_color
    paddle_face = racket_union & ~handle
    code = np.zeros((FRAME_H, FRAME_W), dtype=np.int8)
    code[paddle_face] = 2
    code[handle] = 1
    code[trail] = -1
    code[ball] = -2
    return code


def canonicalize_mask_code(code, side_id):
    return code[..., ::-1].copy() if int(side_id) == 1 else np.asarray(code).copy()


def action_from_canonical(action, side_id):
    arr = np.asarray(action, dtype=np.int64).copy()
    if int(side_id) == 1:  # right side: swap horizontal + rotation directions (1<->2)
        for dim in (1, 2):
            v = arr[dim]
            arr[dim] = 2 if v == 1 else (1 if v == 2 else v)
    return arr


# --------------------------------------------------------------- model factory (torch, shared)
def _make_infer(side_id, deterministic, force_cpu, torch_threads=None):
    """Import torch, build the IMPALA agent, load the weights, warm up, and return an
    infer(raw_frame) -> np.int8[3] closure. Shared by the child worker (with private threads)
    AND the in-process fallback (torch_threads=None: never touch the shared process's setting)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
    from collections import deque

    if torch_threads:
        torch.set_num_threads(int(torch_threads))
    use_cuda = (not force_cpu) and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    class ResidualBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv0 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

        def forward(self, x):
            residual = x
            x = F.relu(x)
            x = self.conv0(x)
            x = F.relu(x)
            x = self.conv1(x)
            return x + residual

    class ConvSequence(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.res0 = ResidualBlock(out_channels)
            self.res1 = ResidualBlock(out_channels)

        def forward(self, x):
            x = self.conv(x)
            x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1)
            x = self.res0(x)
            x = self.res1(x)
            return x

    class ImpalaCNN(nn.Module):
        def __init__(self, input_shape=(STACK_SIZE, FRAME_H, FRAME_W), channels=(32, 64, 64), hidden_dim=512):
            super().__init__()
            in_channels = int(input_shape[0])
            layers = []
            for out_channels in channels:
                layers.append(ConvSequence(in_channels, int(out_channels)))
                in_channels = int(out_channels)
            self.conv = nn.Sequential(*layers)
            with torch.no_grad():
                flat_dim = int(np.prod(self.conv(torch.zeros(1, *tuple(input_shape))).shape[1:]))
            self.fc = nn.Sequential(nn.Flatten(), nn.ReLU(), nn.Linear(flat_dim, int(hidden_dim)), nn.ReLU())

        def forward(self, x):
            return self.fc(self.conv(x.float()))

    class Agent(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = ImpalaCNN()
            self.actor = nn.ModuleList([nn.Linear(512, 3) for _ in range(3)])
            self.score_critic = nn.Linear(512, 1)
            self.shape_critic = nn.Linear(512, 1)

        def act(self, obs):
            feat = self.encoder(obs)
            logits = torch.stack([head(feat) for head in self.actor], dim=1)
            if deterministic:
                return logits.argmax(dim=-1)
            return Categorical(logits=logits.float()).sample()

    model = Agent()
    model.load_state_dict(torch.load(_MODEL_PATH, map_location="cpu")["model_state"])
    model.to(device).eval()
    frames = deque(maxlen=STACK_SIZE)

    def infer(raw):
        with torch.inference_mode():
            code = canonicalize_mask_code(signed_mask_code(raw), side_id)
            frames.append(code)
            fr = list(frames)
            if len(fr) < STACK_SIZE:
                fr = [fr[0]] * (STACK_SIZE - len(fr)) + fr
            stack = np.stack(fr, axis=0).astype(np.float32) * SIGNED_CODE_TO_VALUE
            obs = torch.from_numpy(stack[None]).to(device).float()
            canonical = model.act(obs)[0].cpu().numpy().astype(np.int64)
            return action_from_canonical(canonical, side_id).astype(np.int8)

    for _ in range(20):  # warmup: the first match frames are never cold
        infer(np.random.rand(3, 84, 168).astype(np.float32))
    frames.clear()
    return infer


# ------------------------------------------------------------------------- child (worker) side
def _worker_main(side_id, deterministic, force_cpu):
    """Runs in the child process (this file invoked with --worker). Owns its own GIL/threads:
    a reader thread keeps only the NEWEST frame from stdin; the main loop runs the model on it and
    writes each completed action to stdout. Exits by itself when stdin hits EOF (driver gone)."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    infer = _make_infer(side_id, deterministic, force_cpu, torch_threads=CHILD_TORCH_THREADS)

    stdout.write(b"RDY0")
    stdout.flush()

    newest = {"buf": None, "n": 0}  # parent counters start at 1, so n=0 == "nothing yet"
    cond = threading.Condition()
    eof = {"hit": False}

    def reader():
        while True:
            hdr = stdin.read(_HDR.size)
            if len(hdr) < _HDR.size:
                break  # EOF: driver process is gone
            _marker, length, counter = _HDR.unpack(hdr)
            payload = stdin.read(length)
            if len(payload) < length:
                break
            with cond:
                newest["buf"] = payload
                newest["n"] = counter
                cond.notify()
        with cond:
            eof["hit"] = True
            cond.notify()

    threading.Thread(target=reader, daemon=True).start()

    last_done = 0
    while True:
        with cond:
            while newest["n"] == last_done and not eof["hit"]:
                cond.wait()
            if newest["n"] == last_done:  # EOF and nothing pending -> exit NOW.
                # os._exit skips interpreter finalization, which would otherwise fatal on the
                # daemon reader thread still holding the buffered-stdin lock.
                import os as _os
                _os._exit(0)
            payload = newest["buf"]
            last_done = newest["n"]
        raw = np.frombuffer(payload, dtype=np.float32).reshape(3, 84, 168)
        action = infer(raw)
        stdout.write(struct.pack("<bbbB", int(action[0]), int(action[1]), int(action[2]), last_done % 256))
        stdout.flush()


# ------------------------------------------------------------------------- parent (driver) side
class TeamY:
    def __init__(self):
        self._lock = threading.Lock()
        self._latest = np.zeros(3, dtype=np.int32)
        self.version = 0  # completed inferences (exposed for testing/monitoring)
        self._counter = 0
        self._infer = None          # in-process fallback closure (built lazily)
        self.mode = "fast"
        self.proc = None
        try:
            self._start_worker()
            print(
                f"[{type(self).__name__}] FAST mode: worker pid={self.proc.pid} os={sys.platform} "
                f"device={'cpu' if FORCE_CPU else 'cuda-if-available'} "
                f"mode={'argmax' if DETERMINISTIC else 'sample'} threads={CHILD_TORCH_THREADS}",
                flush=True,
            )
        except Exception as exc:
            print(
                f"[{type(self).__name__}] WARNING: subprocess inference unavailable ({exc}); "
                f"DEGRADED to simple in-process inference.",
                flush=True,
            )
            self._enter_simple_mode()

    # ----- fast path -----
    def _start_worker(self):
        creationflags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW on Windows
        self.proc = subprocess.Popen(
            [
                sys.executable, str(_THIS_FILE), "--worker",
                str(SIDE_ID), "1" if DETERMINISTIC else "0", "1" if FORCE_CPU else "0",
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None,
            cwd=str(_THIS_FILE.parent), creationflags=creationflags,
        )
        atexit.register(self._shutdown)
        # Ready handshake WITH timeout (cross-platform: a plain pipe read cannot be timed out
        # portably, so read it in a helper thread and join with a deadline).
        ready = {}

        def wait_ready():
            try:
                ready["tag"] = self.proc.stdout.read(4)
            except Exception as read_exc:  # pragma: no cover
                ready["tag"] = repr(read_exc).encode()

        waiter = threading.Thread(target=wait_ready, daemon=True)
        waiter.start()
        waiter.join(timeout=WORKER_READY_TIMEOUT)
        if ready.get("tag") != b"RDY0":
            try:
                self.proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"worker not ready within {WORKER_READY_TIMEOUT:.0f}s (got {ready.get('tag')!r})")
        self._reader_thread = threading.Thread(target=self._reader, daemon=True)
        self._reader_thread.start()

    def _shutdown(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()  # child sees EOF and exits on its own
        except Exception:
            pass
        try:
            self.proc.wait(timeout=1.5)
        except Exception:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.5)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=1.0)
                except Exception:
                    pass
        try:
            reader = getattr(self, "_reader_thread", None)
            if reader is not None:
                reader.join(timeout=1.0)  # let the reader see EOF before teardown
        except Exception:
            pass

    def _reader(self):
        while True:
            data = self.proc.stdout.read(4)
            if len(data) < 4:
                return  # child exited
            a0, a1, a2, _n = struct.unpack("<bbbB", data)
            with self._lock:
                self._latest[:] = (a0, a1, a2)
                self.version += 1

    # ----- fallback path -----
    def _enter_simple_mode(self):
        """Degrade to plain in-process synchronous inference (the original simple submission).
        Deliberately does NOT touch thread counts or processes. On failure -> 'dead' mode: keep
        returning the last action so the match itself never crashes."""
        try:
            if self._infer is None:
                self._infer = _make_infer(SIDE_ID, DETERMINISTIC, FORCE_CPU, torch_threads=None)
            self.mode = "simple"
            print(f"[{type(self).__name__}] simple in-process inference is ACTIVE.", flush=True)
        except Exception as exc:
            self.mode = "dead"
            print(
                f"[{type(self).__name__}] ERROR: fallback inference also failed ({exc}); "
                f"holding the last action.",
                flush=True,
            )

    # ----- driver entry point -----
    def policy(self, observation, reward):
        a = observation
        while isinstance(a, dict):
            a = a.get("observation", next(iter(a.values())))
        if isinstance(a, (list, tuple)):
            a = a[0]
        raw = np.ascontiguousarray(np.asarray(a, dtype=np.float32))

        if self.mode == "fast":
            self._counter += 1
            try:
                if self.proc.poll() is not None:
                    raise BrokenPipeError(f"worker exited with code {self.proc.returncode}")
                payload = raw.tobytes()
                self.proc.stdin.write(_HDR.pack(3, len(payload), self._counter))
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
                with self._lock:
                    return self._latest.copy()
            except (BrokenPipeError, OSError, ValueError) as exc:
                print(
                    f"[{type(self).__name__}] WARNING: inference worker died mid-match ({exc}); "
                    f"DEGRADED to simple in-process inference.",
                    flush=True,
                )
                self._enter_simple_mode()

        if self.mode == "simple":
            action = self._infer(raw)
            with self._lock:
                self._latest[:] = action
                self.version += 1

        with self._lock:
            return self._latest.copy()


if __name__ == "__main__" and len(sys.argv) >= 2 and sys.argv[1] == "--worker":
    _worker_main(
        int(sys.argv[2]) if len(sys.argv) >= 3 else SIDE_ID,
        len(sys.argv) >= 4 and sys.argv[3] == "1",
        len(sys.argv) < 5 or sys.argv[4] == "1",
    )
