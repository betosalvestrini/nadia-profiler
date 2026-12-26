<p align="center">
  <img src="assets/logo.jpg" alt="nadia-profiler Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-profiler

**N.A.D.I.A. Layer 1 (Service 0) — Host Profiler & Deterministic Memory Governor**

Standalone hardware probing, RAM-tier classification, bandwidth estimation, memory budgeting, and opt-in OS tuning audit for **Linux and Windows** (macOS planned for a future release). Drop it into any Python LLM app to stop guessing what fits in 4–16 GB RAM.

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem — **zero dependency on the `NADIA` orchestrator**.

## Why Use It Standalone?
- Only depends on `pydantic>=2.7` and `psutil>=6.0`.
- Detects RAM tier (`4gb`, `8gb`, `16gb`, `16gb+`), CPU cores & SIMD ISA (`AVX-512 VNNI/VBMI`, `AVX2`, `ARM NEON+dotprod`), storage class (`NVMe`/`SATA SSD`/`HDD`), and accelerators (`Vulkan iGPU`, `Intel SYCL/OpenVINO`, `Snapdragon Hexagon NPU`).
- Computes conservative OS-headroom, weight, KV-cache, and scratch budgets to prevent OOM kills and swap collapse.
- Includes pure, unit-testable parsers for Linux `vulkaninfo`/sysfs and Windows CIM/WMI JSON.

## Install

```bash
pip install git+https://github.com/betosalvestrini/nadia-profiler.git
# Or for local development:
pip install -e ".[dev]"
```

## Quickstart (CLI & Python)

### Standalone JSON CLI
```bash
python -m nadia_profiler
python -m nadia_profiler --bench-bw
```

### Embed in Your Own Python Project
```python
from nadia_profiler import (
    StorageClass,
    audit_os_tuning,
    compute_memory_budget,
    probe_hardware,
    simulate_profile,
)

# 1. Probe live hardware and compute safe budget
profile = probe_hardware()
budget = compute_memory_budget(profile)
print(f"{profile.ram_tier.value} | budget={budget.total_model_budget_gb:.2f} GB | ctx={budget.default_ctx}")
print("Accelerators:", [(a.kind.value, a.name) for a in profile.accelerators])

# 2. Simulate a constrained 4 GB HDD machine for CI/testing
legacy = simulate_profile(ram_gb=4.0, storage=StorageClass.HDD, channels=1)
legacy_budget = compute_memory_budget(legacy)
print("4 GB warnings:", legacy_budget.warnings)

# 3. Audit OS memory tuning (read-only)
report = audit_os_tuning(profile)
for item in report.items:
    print(item.name, item.status, item.recommendation)
```

## Key Public API

| Symbol | Purpose |
| :--- | :--- |
| `probe_hardware(bench_bw=False)` | Collect live `HardwareProfile` on Linux or Windows |
| `simulate_profile(...)` | Build a synthetic `HardwareProfile` for testing or planning |
| `compute_memory_budget(profile)` | Emit deterministic `MemoryBudget` (weights, KV, scratch, `allow_mlock`) |
| `audit_os_tuning(profile)` | Read-only check for `vm.swappiness`, `memlock`, and swap pressure |
| `apply_linux_tuning(...)` | Opt-in Linux tuning helper |
| `parse_win_compute_accelerators_json(...)` | Parse Windows Adreno GPU / Hexagon NPU entries |
| `parse_linux_vulkan_summary(...)` | Parse `vulkaninfo --summary`, filtering `llvmpipe` software renderers |

## Ecosystem

| Layer | Repository | Role |
| :--- | :--- | :--- |
| Layer 1 | **nadia-profiler** (this repo) | Hardware probe & memory governor |
| Layer 2 | [nadia-router](https://github.com/betosalvestrini/nadia-router) | CPU/GPU/NPU execution dispatcher |
| Layer 3 | [nadia-compute](https://github.com/betosalvestrini/nadia-compute) | Backend adapters & prebuilt installer |
| Layer 4 | [nadia-memory](https://github.com/betosalvestrini/nadia-memory) | `mmap`/`mlock`/MoE residency & reservations |
| Layer 5 | [nadia-vision](https://github.com/betosalvestrini/nadia-vision) | Zero-residency optical OCR recall |
| Layer 6 | [nadia-voice](https://github.com/betosalvestrini/nadia-voice) | On-demand VAD/STT/TTS voice contracts |
| Orchestrator | [NADIA](https://github.com/betosalvestrini/NADIA) | CLI, catalogs, web search, gateway |

## Test

```bash
ruff check src tests
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
