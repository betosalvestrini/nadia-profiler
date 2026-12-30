"""N.A.D.I.A. Layer 1 (Service 0): Host Profiler & Deterministic Memory Governor."""

from nadia_profiler.governor import (
    apply_linux_tuning,
    audit_os_tuning,
    compute_memory_budget,
)
from nadia_profiler.models import (
    AcceleratorInfo,
    AcceleratorKind,
    HardwareProfile,
    MemoryBudget,
    RamTier,
    SimdCapabilities,
    StorageClass,
    TuningCheckItem,
    TuningReport,
)
from nadia_profiler.probe import (
    benchmark_memory_bandwidth_gbps,
    classify_ram_tier,
    clear_probe_cache,
    estimate_bandwidth_gbps,
    parse_linux_storage,
    parse_linux_vulkan_summary,
    parse_macos_sysctl,
    parse_macos_system_profiler_gpu,
    parse_proc_cpuinfo,
    parse_win_batched_probe_json,
    parse_win_compute_accelerators_json,
    parse_win_physical_disk_json,
    parse_win_physical_memory_json,
    probe_hardware,
    probe_hardware_cached,
    simulate_profile,
)

__version__ = "0.4.0"

__all__ = [
    "AcceleratorInfo",
    "AcceleratorKind",
    "HardwareProfile",
    "MemoryBudget",
    "RamTier",
    "SimdCapabilities",
    "StorageClass",
    "TuningCheckItem",
    "TuningReport",
    "apply_linux_tuning",
    "audit_os_tuning",
    "benchmark_memory_bandwidth_gbps",
    "classify_ram_tier",
    "clear_probe_cache",
    "compute_memory_budget",
    "estimate_bandwidth_gbps",
    "parse_linux_storage",
    "parse_linux_vulkan_summary",
    "parse_macos_sysctl",
    "parse_macos_system_profiler_gpu",
    "parse_proc_cpuinfo",
    "parse_win_batched_probe_json",
    "parse_win_compute_accelerators_json",
    "parse_win_physical_disk_json",
    "parse_win_physical_memory_json",
    "probe_hardware",
    "probe_hardware_cached",
    "simulate_profile",
]
