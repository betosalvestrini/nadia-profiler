# AGENTS.md — nadia-profiler

**Layer 1 (Service 0)** of [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA): standalone host hardware profiler, deterministic RAM-tier budget governor, and OS tuning auditor.

- **Dependencies**: `pydantic>=2.7`, `psutil>=6.0` (no orchestrator dependency).
- **Platform support**: Linux and Windows (macOS planned later).
- **Key exports**: `probe_hardware`, `simulate_profile`, `compute_memory_budget`, `audit_os_tuning`, `apply_linux_tuning`, `HardwareProfile`, `MemoryBudget`, `RamTier`, `StorageClass`, `AcceleratorKind`, `parse_win_compute_accelerators_json`, `parse_linux_vulkan_summary`.
- **Standalone CLI**: `python -m nadia_profiler [--bench-bw]` (prints JSON `{"profile": ..., "budget": ...}`).

## Commands
```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

## Invariants
- Guard `psutil.swap_memory()` against Windows PDH `RuntimeError` / `OSError`.
- Filter software Vulkan renderers (`llvmpipe`) on Linux.
- Keep Windows accelerator parsing pure and unit-testable (`parse_win_compute_accelerators_json`).
- Keep `nadia-profiler` free of imports from any other `nadia-*` package.
