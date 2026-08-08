"""RGB-to-signed-mask preprocessing and canonical mirror helpers.

The official model input is a single float32 channel stacked over time:
face=1.0, handle=0.5, ball=-1.0, trail=-0.5, background=0.0.

For cache efficiency this module stores masks as int8 codes:
face=2, handle=1, ball=-2, trail=-1, background=0.
The tensor conversion multiplies by 0.5 to recover the requested values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .config import Config, add_path_arguments, make_config, path_overrides_from_args, resolve_path


FRAME_H = 51
FRAME_W = 131
SIGNED_CODE_TO_VALUE = 0.5

BACKGROUND_COLORS = {
    "court_light_blue": (144, 220, 254),
    "court_dark_blue": (64, 111, 190),
    "line_pure_white": (255, 255, 255),
    "line_soft_white_1": (205, 217, 246),
    "line_soft_white_2": (210, 232, 255),
    "line_soft_white_3": (184, 210, 248),
}
BACKGROUND_TOLERANCE = 5


def obs_to_rgb_uint8(obs: np.ndarray) -> np.ndarray:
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


def crop_rgb(obs: np.ndarray, crop_box: Sequence[int] | None = None) -> np.ndarray:
    image = obs_to_rgb_uint8(obs)
    if image.shape[:2] == (FRAME_H, FRAME_W):
        return image.copy()
    if crop_box is None:
        raise ValueError(f"Observation is not 51x131 and no crop box was provided: {image.shape}")
    x1, y1, x2, y2 = [int(v) for v in crop_box]
    cropped = image[y1:y2, x1:x2]
    if cropped.shape[:2] != (FRAME_H, FRAME_W):
        raise ValueError(f"Crop must produce 51x131, got {cropped.shape}")
    return cropped.copy()


def color_range_mask(
    image_rgb: np.ndarray,
    colors_rgb: Iterable[Tuple[int, int, int]],
    tolerance: int = BACKGROUND_TOLERANCE,
) -> np.ndarray:
    image_i16 = image_rgb.astype(np.int16)
    palette = np.array(list(colors_rgb), dtype=np.int16)
    diff = np.abs(image_i16[:, :, None, :] - palette[None, None, :, :])
    return (diff <= int(tolerance)).all(axis=-1).any(axis=-1)


def foreground_from_background_colors(image_rgb: np.ndarray) -> np.ndarray:
    return ~color_range_mask(image_rgb, BACKGROUND_COLORS.values(), BACKGROUND_TOLERANCE)


def color_masks(frame_rgb: np.ndarray) -> Dict[str, np.ndarray]:
    """Return non-overlapping object masks from RGB color rules."""
    frame = crop_rgb(frame_rgb, crop_box=None)
    r = frame[..., 0].astype(np.int16)
    g = frame[..., 1].astype(np.int16)
    b = frame[..., 2].astype(np.int16)

    foreground = foreground_from_background_colors(frame)
    ball = foreground & (r >= 170) & (g >= 190) & (b <= 150) & (g >= r - 20)
    trail = foreground & ~ball & (g >= 220) & (b >= 150) & (r <= 230)
    racket_union = foreground & ~(ball | trail)

    # Stable deep-green handle cluster observed around RGB=(16,112,94),
    # with nearby bins such as (16,112,80), (0,80,64), and (16,96,80).
    handle_color = (
        (r <= 60)
        & (g >= 70)
        & (g <= 150)
        & (b >= 50)
        & (b <= 135)
        & (g >= r + 35)
        & (b >= r + 30)
        & (np.abs(g - b) <= 55)
    )
    handle = racket_union & handle_color
    paddle_face = racket_union & ~handle
    return {
        "foreground": foreground,
        "ball": ball,
        "trail": trail,
        "racket_union": racket_union,
        "handle": handle,
        "paddle_face": paddle_face,
    }


def signed_mask_code(frame_rgb: np.ndarray) -> np.ndarray:
    masks = color_masks(frame_rgb)
    code = np.zeros((FRAME_H, FRAME_W), dtype=np.int8)
    code[masks["paddle_face"]] = 2
    code[masks["handle"]] = 1
    code[masks["trail"]] = -1
    code[masks["ball"]] = -2
    return code


def code_to_float(mask_code: np.ndarray) -> np.ndarray:
    return np.asarray(mask_code, dtype=np.float32) * SIGNED_CODE_TO_VALUE


def canonicalize_frame(frame_rgb: np.ndarray, side_id: int) -> np.ndarray:
    frame = crop_rgb(frame_rgb, crop_box=None)
    if int(side_id) == 1:
        return frame[:, ::-1].copy()
    return frame.copy()


def canonicalize_mask_code(mask_code: np.ndarray, side_id: int) -> np.ndarray:
    code = np.asarray(mask_code)
    if int(side_id) == 1:
        return code[..., ::-1].copy()
    return code.copy()


def mirror_action(action: np.ndarray | Sequence[int]) -> np.ndarray:
    """Swap horizontal and rotation directions; vertical action is unchanged."""
    arr = np.asarray(action, dtype=np.int64).copy()
    if arr.shape[-1] != 3:
        raise ValueError(f"Expected action with last dimension 3, got {arr.shape}")
    out = arr.copy()
    for dim in (1, 2):
        values = out[..., dim]
        out[..., dim] = np.where(values == 1, 2, np.where(values == 2, 1, values))
    return out.astype(np.int64, copy=False)


def action_to_canonical(action: np.ndarray | Sequence[int], side_id: int) -> np.ndarray:
    return mirror_action(action) if int(side_id) == 1 else np.asarray(action, dtype=np.int64).copy()


def action_from_canonical(action: np.ndarray | Sequence[int], side_id: int) -> np.ndarray:
    return mirror_action(action) if int(side_id) == 1 else np.asarray(action, dtype=np.int64).copy()


def stack_window(
    mask_codes: np.ndarray,
    t: int,
    stack_size: int,
    side_id: int,
    episode_start: np.ndarray | None = None,
) -> np.ndarray:
    t = int(t)
    start = max(0, t - int(stack_size) + 1)
    if episode_start is not None:
        starts = np.flatnonzero(np.asarray(episode_start, dtype=bool)[: t + 1])
        if starts.size:
            start = max(start, int(starts[-1]))
    window = np.asarray(mask_codes[start : t + 1], dtype=np.int8)
    if len(window) == 0:
        raise ValueError("Cannot create a stack window from an empty mask sequence.")
    if len(window) < int(stack_size):
        pad = np.repeat(window[:1], int(stack_size) - len(window), axis=0)
        window = np.concatenate([pad, window], axis=0)
    window = canonicalize_mask_code(window, side_id)
    return code_to_float(window).astype(np.float32, copy=False)


def cache_path_for_npy(source: Path, config: Config) -> Path:
    stat = source.stat()
    key = f"{source.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{config.cache_version}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
    return resolve_path(config.cache_dir) / f"{source.stem}_{digest}_signed_mask_codes.npy"


def load_or_create_mask_codes(source: Path, config: Config, frames: np.ndarray | None = None) -> np.ndarray:
    source = Path(source)
    cache_path = cache_path_for_npy(source, config)
    if cache_path.exists():
        return np.load(cache_path, mmap_mode="r", allow_pickle=False)
    if frames is None:
        data = np.load(source, mmap_mode="r", allow_pickle=False)
        if data.dtype.names is None or "frame" not in data.dtype.names:
            raise ValueError(f"Structured replay must contain a frame field: {source}")
        frames = data["frame"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp.npy")
    try:
        masks = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.int8, shape=(len(frames), FRAME_H, FRAME_W))
        for idx in range(len(frames)):
            masks[idx] = signed_mask_code(crop_rgb(frames[idx], crop_box=None))
            if (idx + 1) % 10000 == 0:
                print(f"[preprocess] cached {idx + 1}/{len(frames)} frames from {source.name}", flush=True)
        masks.flush()
        del masks
        os.replace(tmp_path, cache_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return np.load(cache_path, mmap_mode="r", allow_pickle=False)


def overlay_image(frame_rgb: np.ndarray) -> Image.Image:
    masks = color_masks(frame_rgb)
    image = Image.fromarray(crop_rgb(frame_rgb, crop_box=None)).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    colors = {
        "paddle_face": (255, 126, 40, 170),
        "handle": (0, 190, 120, 180),
        "ball": (255, 245, 30, 210),
        "trail": (0, 230, 220, 180),
    }
    for name, rgba in colors.items():
        ys, xs = np.where(masks[name])
        for x, y in zip(xs.tolist(), ys.tolist()):
            draw.point((x, y), fill=rgba)
    return Image.alpha_composite(image, overlay).convert("RGB")


def visualize_samples(config: Config, max_files: int = 1, frames_per_file: int = 12) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - visualization is optional.
        raise RuntimeError("matplotlib is not available; cannot visualize preprocessing.") from exc
    if plt is None:
        raise RuntimeError("matplotlib is not available; cannot visualize preprocessing.")
    data_dir = resolve_path(config.human_data_dir)
    files = sorted(data_dir.glob("*.npy"))[: int(max_files)]
    if not files:
        raise FileNotFoundError(f"No .npy files found under {data_dir}")
    output_dir = resolve_path(config.diagnostics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[List[np.ndarray]] = []
    labels = ["raw", "overlay", "ball", "trail", "face", "handle", "signed"]
    for path in files:
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        indices = np.linspace(0, len(data) - 1, min(frames_per_file, len(data)), dtype=int)
        for idx in indices:
            frame = crop_rgb(data["frame"][idx], crop_box=None)
            masks = color_masks(frame)
            signed = code_to_float(signed_mask_code(frame))
            rows.append(
                [
                    frame,
                    np.asarray(overlay_image(frame)),
                    masks["ball"].astype(np.float32),
                    masks["trail"].astype(np.float32),
                    masks["paddle_face"].astype(np.float32),
                    masks["handle"].astype(np.float32),
                    signed,
                ]
            )
    fig, axes = plt.subplots(len(rows), len(labels), figsize=(2.3 * len(labels), 1.35 * len(rows)))
    if len(rows) == 1:
        axes = np.asarray([axes])
    for row_idx, row in enumerate(rows):
        for col_idx, item in enumerate(row):
            ax = axes[row_idx, col_idx]
            if item.ndim == 2:
                ax.imshow(item, cmap="coolwarm", vmin=-1, vmax=1)
            else:
                ax.imshow(item)
            ax.set_axis_off()
            if row_idx == 0:
                ax.set_title(labels[col_idx], fontsize=9)
    fig.tight_layout()
    path = output_dir / "preprocess_contact_sheet.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def summary_for_file(path: Path, config: Config) -> Dict[str, object]:
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    masks = load_or_create_mask_codes(path, config, data["frame"])
    stats = {
        "file": path.name,
        "frames": int(len(data)),
        "ball_pixels": int((masks == -2).sum()),
        "trail_pixels": int((masks == -1).sum()),
        "face_pixels": int((masks == 2).sum()),
        "handle_pixels": int((masks == 1).sum()),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    add_path_arguments(parser, data=True)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--max-files", type=int, default=1)
    args = parser.parse_args()
    config = make_config(**path_overrides_from_args(args))
    if args.visualize:
        path = visualize_samples(config, max_files=args.max_files)
        print(f"[preprocess] wrote {path}")
    if args.summary:
        rows = [summary_for_file(path, config) for path in sorted(resolve_path(config.human_data_dir).glob("*.npy"))[: args.max_files]]
        output = resolve_path(config.diagnostics_dir) / "preprocess_summary.json"
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[preprocess] wrote {output}")


if __name__ == "__main__":
    main()
