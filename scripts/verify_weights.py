#!/usr/bin/env python3
"""Verify the submitted BallBallYou competition weight outside this repository."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path


RESOURCE_DIRECTORY_ENV = "BALLBALLYOU_RESOURCES_DIR"
WEIGHT_FILENAME = "BallBallYou_Weight.pt"
SUBMISSION_DIRECTORY = "BallBallYou_FinalSubmission"

EXPECTED_WEIGHT = {
    "bytes": 51_690_017,
    "sha256": "2b55283fe7d113e6b1441afabe47d2ba57f6c385effc7de51bc597eede296ea2",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_weight(location: Path) -> tuple[Path | None, list[Path]]:
    """Resolve either an exact weight file, its directory, or the resource root."""

    if location.is_file():
        return location, [location]

    candidates = [
        location / WEIGHT_FILENAME,
        location / SUBMISSION_DIRECTORY / WEIGHT_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate, candidates
    return None, candidates


def verify(location: Path) -> int:
    path, candidates = locate_weight(location)
    if path is None:
        print("error: submitted competition weight was not found", file=sys.stderr)
        for candidate in candidates:
            print(f"  searched: {candidate}", file=sys.stderr)
        return 2

    try:
        size = path.stat().st_size
        actual = sha256_file(path)
    except OSError as exc:
        print(f"error: cannot verify {path}: {exc}", file=sys.stderr)
        return 2

    expected_size = int(EXPECTED_WEIGHT["bytes"])
    expected_digest = str(EXPECTED_WEIGHT["sha256"])
    if size != expected_size or actual != expected_digest:
        print(f"MISMATCH {path}")
        if size != expected_size:
            print(f"         expected bytes={expected_size}")
            print(f"         actual bytes  ={size}")
        if actual != expected_digest:
            print(f"         expected sha256={expected_digest}")
            print(f"         actual sha256  ={actual}")
        print("Weight verification failed.", file=sys.stderr)
        return 1

    print(f"OK       {path}  bytes={size}  sha256={actual}")
    print("The submitted competition weight passed SHA-256 verification.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the submitted competition weight by exact size and SHA-256. "
            "The file is not deserialized. Verify the external resource before "
            "copying it to submission/ for local inference. Repository checks "
            "intentionally reject model files."
        )
    )
    parser.add_argument(
        "location",
        nargs="?",
        type=Path,
        help=(
            "exact .pt file, BallBallYou_FinalSubmission directory, or external "
            "resource root; defaults to the BALLBALLYOU_RESOURCES_DIR environment "
            "variable"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    location = args.location
    if location is None:
        configured = os.environ.get(RESOURCE_DIRECTORY_ENV)
        if not configured:
            print(
                "error: provide an external weight path or set "
                f"{RESOURCE_DIRECTORY_ENV}",
                file=sys.stderr,
            )
            return 2
        location = Path(configured)
    return verify(location.expanduser().resolve())


if __name__ == "__main__":
    raise SystemExit(main())
