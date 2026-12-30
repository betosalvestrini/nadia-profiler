"""Unit tests for batched Windows probe parser and TTL cache."""

from __future__ import annotations

import json

from nadia_profiler import (
    AcceleratorKind,
    StorageClass,
    clear_probe_cache,
    parse_win_batched_probe_json,
    probe_hardware_cached,
)


def test_parse_win_batched_probe_json() -> None:
    payload = json.dumps(
        {
            "cpu": "Snapdragon(R) X Plus - X1P42100",
            "memory": [
                {"ConfiguredClockSpeed": 8448, "DeviceLocator": "CH0"},
                {"ConfiguredClockSpeed": 8448, "DeviceLocator": "CH1"},
            ],
            "disks": [{"MediaType": "SSD", "BusType": "NVMe", "FriendlyName": "NVMe"}],
            "video": [
                {
                    "Name": "Qualcomm Adreno X1-45 GPU",
                    "AdapterCompatibility": "Qualcomm",
                    "AdapterRAM": 0,
                }
            ],
            "npu": [{"FriendlyName": "Qualcomm Hexagon NPU", "InstanceId": "ROOT\\NPU"}],
        }
    )
    out = parse_win_batched_probe_json(payload, has_vulkan=True)
    assert out["cpu_model"] == "Snapdragon(R) X Plus - X1P42100"
    assert out["memory_channels"] == 2
    assert out["memory_speed_mhz"] == 8448
    assert out["storage_class"] == StorageClass.NVME
    kinds = {a.kind for a in out["accelerators"]}
    assert AcceleratorKind.SNAPDRAGON_NPU in kinds


def test_probe_hardware_cached_reuses_snapshot() -> None:
    clear_probe_cache()
    p1 = probe_hardware_cached(ttl_s=60.0)
    p2 = probe_hardware_cached(ttl_s=60.0)
    assert p1 is p2
    clear_probe_cache()
