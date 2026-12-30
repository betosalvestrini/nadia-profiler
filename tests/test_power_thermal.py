"""Tests for Phase 14 safe battery/thermal telemetry reader."""

from __future__ import annotations

from nadia_profiler import PowerThermalSnapshot, read_power_thermal


def test_read_power_thermal_returns_safe_snapshot() -> None:
    raw = read_power_thermal()
    snap = PowerThermalSnapshot.model_validate(raw)
    assert snap.thermal_source in {"unavailable", "psutil"}
    if snap.battery_percent is not None:
        assert 0.0 <= snap.battery_percent <= 100.0
