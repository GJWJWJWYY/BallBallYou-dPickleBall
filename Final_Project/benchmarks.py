"""Diagnostics for model speed, data, and Unity environment capacity."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from Final_Project.bc_dataset import scan_human_data
from Final_Project.collect_rollouts import run_collection
from Final_Project.config import add_path_arguments, make_config, path_overrides_from_args, resolve_path
from Final_Project.model import Agent, count_parameters
from Final_Project.policy_pool import bc_final_checkpoint_path


def benchmark_model(config, batch_size: int = 1, repeats: int = 200) -> Dict[str, object]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    rows = []
    for device_name in devices:
        device = torch.device(device_name)
        model = Agent(
            input_shape=(config.stack_size, config.frame_height, config.frame_width),
            impala_channels=config.impala_channels,
            hidden_dim=config.hidden_dim,
        ).to(device)
        model.eval()
        obs = torch.randn(batch_size, config.stack_size, config.frame_height, config.frame_width, device=device)
        for _ in range(10):
            with torch.inference_mode():
                model.get_action_and_value(obs)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            with torch.inference_mode():
                model.get_action_and_value(obs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "device": device_name,
                "batch_size": batch_size,
                "repeats": repeats,
                "seconds": elapsed,
                "forward_per_second": repeats * batch_size / max(elapsed, 1e-9),
                "ms_per_forward_batch": elapsed * 1000.0 / repeats,
                "cuda_peak_memory_mb": (
                    torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
                ),
            }
        )
    return {"parameters": count_parameters(model), "results": rows}


def benchmark_env_capacity(config, candidates: List[int], seconds: float) -> List[Dict[str, object]]:
    rows = []
    for candidate_index, num_envs in enumerate(candidates):
        values = config.to_dict()
        values.update(
            {
                "num_envs": int(num_envs),
                "collect_seconds": float(seconds),
                "worker_id_start": int(config.worker_id_start) + candidate_index * 1000,
                "save_incomplete_diagnostics": bool(config.export_rollout_pngs),
            }
        )
        cfg = make_config(**values)
        started = time.time()
        try:
            summaries = run_collection(cfg, stage="initial")
            ok = len(summaries) == int(num_envs) and all(
                item.get("last_error") in (None, "") and int(item.get("steps", 0)) > 0 for item in summaries
            )
            rows.append(
                {
                    "num_envs": int(num_envs),
                    "ok": bool(ok),
                    "elapsed": time.time() - started,
                    "summaries": summaries,
                }
            )
        except Exception as exc:
            rows.append({"num_envs": int(num_envs), "ok": False, "elapsed": time.time() - started, "error": repr(exc)})
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_path_arguments(parser, data=True, unity=True)
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--data", action="store_true")
    parser.add_argument("--env-capacity", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--candidates", type=int, nargs="*", default=[8, 12, 16])
    parser.add_argument("--collect-seconds", type=float, default=30.0)
    parser.add_argument("--policy-device", type=str, default=None)
    parser.add_argument("--capacity-checkpoint", choices=["latest", "bc_final"], default="latest")
    parser.add_argument("--save-pngs", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = make_config(
        rollout_policy_device=args.policy_device,
        export_rollout_pngs=args.save_pngs,
        **path_overrides_from_args(args),
    )
    if args.capacity_checkpoint == "bc_final":
        config.rollout_checkpoint_path = str(bc_final_checkpoint_path(config))
    report: Dict[str, object] = {}
    if args.model:
        report["model"] = benchmark_model(config, batch_size=args.batch_size, repeats=args.repeats)
    if args.data:
        report["data"] = scan_human_data(config)
    if args.env_capacity:
        report["env_capacity"] = benchmark_env_capacity(config, args.candidates, args.collect_seconds)
    output = resolve_path(config.diagnostics_dir) / f"benchmark_{int(time.time())}.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[benchmarks] wrote {output}")


if __name__ == "__main__":
    main()
