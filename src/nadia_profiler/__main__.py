"""CLI entry point for standalone ``python -m nadia_profiler`` usage."""

from __future__ import annotations

import argparse
import json

from nadia_profiler.governor import compute_memory_budget
from nadia_profiler.probe import probe_hardware


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nadia-profiler",
        description="Probe host hardware and emit a deterministic JSON memory budget.",
    )
    parser.add_argument(
        "--bench-bw",
        action="store_true",
        help="Run a short sequential memory bandwidth micro-benchmark.",
    )
    args = parser.parse_args(argv)
    profile = probe_hardware(bench_bw=args.bench_bw)
    budget = compute_memory_budget(profile)
    payload = {
        "profile": profile.model_dump(mode="json"),
        "budget": budget.model_dump(mode="json"),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
