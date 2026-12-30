"""Tests for macOS Apple Silicon / Metal hardware probing and tuning audit."""

from __future__ import annotations

import json

from nadia_profiler import (
    AcceleratorKind,
    StorageClass,
    audit_os_tuning,
    parse_macos_sysctl,
    parse_macos_system_profiler_gpu,
    simulate_profile,
)


def test_parse_macos_sysctl_apple_silicon() -> None:
    sample = (
        "machdep.cpu.brand_string: Apple M3 Pro\n"
        "hw.optional.arm64: 1\n"
        "hw.physicalcpu: 12\n"
        "hw.logicalcpu: 12\n"
        "hw.memsize: 38654705664\n"
    )
    info = parse_macos_sysctl(sample)
    assert info["cpu_model"] == "Apple M3 Pro"
    assert info["physical_cores"] == 12
    assert info["total_ram_gb"] == 36.0
    assert info["is_apple_silicon"] is True
    assert info["simd"].neon is True
    assert info["simd"].i8mm is True


def test_parse_macos_system_profiler_gpu() -> None:
    raw = json.dumps(
        {
            "SPDisplaysDataType": [
                {
                    "sppci_model": "Apple M3 Pro",
                    "spdisplays_vendor": "sppci_vendor_Apple",
                    "sppci_cores": "18",
                }
            ]
        }
    )
    accels = parse_macos_system_profiler_gpu(raw)
    kinds = {a.kind for a in accels}
    assert AcceleratorKind.APPLE_METAL in kinds
    assert AcceleratorKind.APPLE_ANE in kinds
    metal = next(a for a in accels if a.kind == AcceleratorKind.APPLE_METAL)
    assert metal.compute_api == "metal"
    assert "18 cores" in metal.name


def test_audit_os_tuning_macos() -> None:
    profile = simulate_profile(16.0, storage=StorageClass.NVME, os_name="macos", simd_level="neon")
    report = audit_os_tuning(profile)
    assert report.all_ok is True
    assert any("Metal" in item.name for item in report.items)
