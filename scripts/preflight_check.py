#!/usr/bin/env python3
"""Check that the public repository contains no weights or private artifacts."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path


MIB = 1024 * 1024
DEFAULT_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_DIRECTORY_NAMES = {
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    ".idea",
    ".vscode",
    "build",
    "cache",
    "checkpoint",
    "checkpoints",
    "data",
    "dataset",
    "datasets",
    "diagnostics",
    "dist",
    "logs",
    "model_pool",
    "outputs",
    "rollouts",
    "runs",
    "tensorboard",
    "unitybuild",
    "wandb",
    "weights",
}

FORBIDDEN_SUFFIXES = {
    ".7z",
    ".app",
    ".avi",
    ".bin",
    ".bz2",
    ".ckpt",
    ".csv",
    ".dll",
    ".dylib",
    ".err",
    ".engine",
    ".exe",
    ".feather",
    ".gz",
    ".gguf",
    ".h5",
    ".hdf5",
    ".jsonl",
    ".joblib",
    ".key",
    ".log",
    ".mkv",
    ".mlmodel",
    ".mov",
    ".mp4",
    ".npy",
    ".npz",
    ".onnx",
    ".out",
    ".parquet",
    ".pem",
    ".pickle",
    ".pkl",
    ".pb",
    ".pt",
    ".pth",
    ".rar",
    ".so",
    ".safetensors",
    ".tar",
    ".tflite",
    ".torchscript",
    ".tgz",
    ".tsv",
    ".unity3d",
    ".webm",
    ".whl",
    ".weights",
    ".x86_64",
    ".xz",
    ".zip",
}

FORBIDDEN_FILENAMES = {".ds_store", "thumbs.db"}

TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".gitignore",
    ".ini",
    ".json",
    ".md",
    ".ps1",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}

SECRET_PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,255}\b"),
    "API token": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "Slack token": re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    "assigned secret": re.compile(
        r"(?i)\b(?:api[_-]?key|client[_-]?secret|password|secret[_-]?key)\b"
        r"\s*[:=]\s*['\"][A-Za-z0-9_./+=-]{16,}['\"]"
    ),
}

# These identify machine-specific user paths, not portable paths such as
# /dev/null or documentation URLs.
ABSOLUTE_PATH_PATTERNS = {
    "Unix user-home path": re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/"),
    "mounted user path": re.compile(r"/media/[A-Za-z0-9._-]+/"),
    "Windows user-home path": re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+\\", re.IGNORECASE),
}

REQUIRED_FILES = {
    ".gitignore",
    "LICENSE",
    "LICENSES/Apache-2.0.txt",
    "NOTICE.md",
    "README.md",
    "README.zh-CN.md",
    "environment.yml",
    "pyproject.toml",
    "submission/README.md",
    "submission/teamX.py",
    "submission/teamY.py",
}


def is_text_candidate(path: Path) -> bool:
    return path.name in {"LICENSE", "NOTICE"} or path.suffix.lower() in TEXT_SUFFIXES


def iter_tree(root: Path):
    """Yield entries deterministically while ignoring only local Git metadata."""

    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames.sort(key=str.casefold)
        filenames.sort(key=str.casefold)
        dirnames[:] = [name for name in dirnames if name != ".git"]
        base = Path(directory)
        for name in dirnames:
            yield base / name
        for name in filenames:
            yield base / name


def check_tree(root: Path, max_total_bytes: int, max_file_bytes: int) -> list[str]:
    findings: list[str] = []
    repository_bytes = 0
    repository_file_count = 0

    for required in sorted(REQUIRED_FILES):
        if not (root / required).is_file():
            findings.append(f"missing required file: {required}")

    for path in iter_tree(root):
        relative = path.relative_to(root)
        display = relative.as_posix()

        if path.is_symlink():
            findings.append(f"symbolic link is not allowed: {display}")
            continue

        if path.is_dir():
            lower_directory = path.name.casefold()
            if (
                lower_directory in FORBIDDEN_DIRECTORY_NAMES
                or lower_directory == "dpickleball buildfiles"
                or lower_directory.startswith("unitybuild")
                or lower_directory.endswith(".app")
                or lower_directory.endswith(".egg-info")
                or lower_directory.endswith("_data")
            ):
                findings.append(f"forbidden generated/data directory: {display}/")
            continue

        if not path.is_file():
            findings.append(f"non-regular file is not allowed: {display}")
            continue

        try:
            size = path.stat().st_size
        except OSError as exc:
            findings.append(f"cannot stat {display}: {exc}")
            continue

        repository_file_count += 1
        repository_bytes += size

        lower_name = path.name.casefold()
        lower_suffix = path.suffix.casefold()
        if lower_name in FORBIDDEN_FILENAMES:
            findings.append(f"forbidden metadata file: {display}")
        if lower_suffix in FORBIDDEN_SUFFIXES:
            findings.append(f"forbidden binary/archive extension: {display}")
        if size > max_file_bytes:
            findings.append(
                f"file exceeds {max_file_bytes / MIB:.1f} MiB: "
                f"{display} ({size / MIB:.2f} MiB)"
            )

        if not is_text_candidate(path) or size > 2 * MIB:
            continue
        try:
            raw = path.read_bytes()
        except OSError as exc:
            findings.append(f"cannot read {display}: {exc}")
            continue
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        for line_number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(line):
                    findings.append(f"possible {label}: {display}:{line_number}")
            for label, pattern in ABSOLUTE_PATH_PATTERNS.items():
                if pattern.search(line):
                    findings.append(f"machine-specific {label}: {display}:{line_number}")

    if repository_bytes > max_total_bytes:
        findings.append(
            f"repository exceeds {max_total_bytes / MIB:.1f} MiB: "
            f"{repository_bytes / MIB:.2f} MiB across "
            f"{repository_file_count} files"
        )

    print(
        f"Scanned {repository_file_count} repository files "
        f"({repository_bytes / MIB:.2f} MiB) under {root}"
    )
    return findings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Check the repository for model weights, oversized files, "
            "datasets, archives, build products, likely secrets, and "
            "machine-specific paths."
        )
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=DEFAULT_ROOT,
        help="repository root (default: repository containing this script)",
    )
    parser.add_argument("--max-total-mib", type=float, default=25.0)
    parser.add_argument("--max-file-mib", type=float, default=10.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"error: repository root is not a directory: {root}", file=sys.stderr)
        return 2
    if args.max_total_mib <= 0 or args.max_file_mib <= 0:
        print("error: size limits must be positive", file=sys.stderr)
        return 2

    findings = check_tree(
        root,
        max_total_bytes=int(args.max_total_mib * MIB),
        max_file_bytes=int(args.max_file_mib * MIB),
    )
    if findings:
        print("\nPreflight failed:", file=sys.stderr)
        for finding in findings:
            print(f"  - {finding}", file=sys.stderr)
        return 1

    print("Preflight passed: repository contains no weights or forbidden artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
