"""Unit tests for nadia-profiler."""

from __future__ import annotations

import json

from nadia_profiler import (
    AcceleratorKind,
    RamTier,
    StorageClass,
    classify_ram_tier,
    compute_memory_budget,
    estimate_bandwidth_gbps,
    parse_linux_storage,
    parse_linux_vulkan_summary,
    parse_proc_cpuinfo,
    parse_win_compute_accelerators_json,
    parse_win_physical_disk_json,
    parse_win_physical_memory_json,
    probe_hardware,
    simulate_profile,
)


def test_live_probe_smoke() -> None:
    profile = probe_hardware()
    assert profile.total_ram_gb > 0
    assert profile.physical_cores >= 1


def test_linux_vulkan_summary_filters_llvmpipe() -> None:
    sw_only = """
    GPU0:
        deviceType = PHYSICAL_DEVICE_TYPE_CPU
        deviceName = llvmpipe (LLVM 17.0.6, 256 bits)
    """
    assert parse_linux_vulkan_summary(sw_only) == []

    real_igpu = """
    GPU0:
        deviceType = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        deviceName = Intel(R) Iris(R) Xe Graphics
    """
    parsed = parse_linux_vulkan_summary(real_igpu)
    assert len(parsed) == 1
    assert parsed[0].kind == AcceleratorKind.VULKAN_IGPU


def test_parse_win_compute_accelerators_hexagon_npu() -> None:
    raw = json.dumps(
        {
            "FriendlyName": "Snapdragon(R) X Plus - X1P42100 - Qualcomm(R) Hexagon(TM) NPU",
            "InstanceId": "ACPI\\QCOM0D0A\\2&DABA3FF&0",
        }
    )
    found = parse_win_compute_accelerators_json(raw)
    assert len(found) == 1
    assert found[0].kind == AcceleratorKind.SNAPDRAGON_NPU
    assert found[0].vendor == "qualcomm"


def test_parsers_and_budgets() -> None:
    assert classify_ram_tier(4.0) == RamTier.TIER_4GB
    assert classify_ram_tier(16.0) == RamTier.TIER_12_16GB
    assert estimate_bandwidth_gbps(RamTier.TIER_8GB, 1, 3200) < estimate_bandwidth_gbps(
        RamTier.TIER_8GB, 2, 3200
    )
    caps = parse_proc_cpuinfo("flags : avx2 avx512f avx512_vnni avx512_vbmi\n")
    assert caps.avx512_vnni and caps.avx512_vbmi
    ch, spd = parse_win_physical_memory_json(
        json.dumps({"ConfiguredClockSpeed": 2666, "DeviceLocator": "DIMM A1"})
    )
    assert (ch, spd) == (1, 2666)
    assert (
        parse_win_physical_disk_json(json.dumps({"BusType": "NVMe", "MediaType": "SSD"}))
        == StorageClass.NVME
    )
    assert parse_linux_storage("nvme0n1", "0") == StorageClass.NVME
    budget = compute_memory_budget(simulate_profile(4.0, StorageClass.HDD, channels=1))
    assert budget.total_model_budget_gb <= 2.5
    assert budget.allow_mlock is False


def test_module_cli_outputs_json(capsys) -> None:
    from nadia_profiler.__main__ import main

    exit_code = main([])
    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert "profile" in data and "budget" in data
    assert "ram_tier" in data["profile"]
    assert "total_model_budget_gb" in data["budget"]
