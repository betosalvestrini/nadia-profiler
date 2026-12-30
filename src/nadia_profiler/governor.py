"""Deterministic Memory Governor and opt-in OS tuning audit/helper."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import psutil

from nadia_profiler.models import (
    HardwareProfile,
    MemoryBudget,
    RamTier,
    StorageClass,
    TuningCheckItem,
    TuningReport,
)


def compute_memory_budget(profile: HardwareProfile) -> MemoryBudget:
    """Compute conservative per-tier memory and KV-cache budgets."""
    warnings: list[str] = []

    if profile.ram_tier == RamTier.TIER_4GB:
        total_budget = min(profile.available_ram_gb * 0.90, 2.5)
        kv_budget = 0.25
        scratch = 0.20
        default_ctx = 2048
        kv_quant = "q8_0"
    elif profile.ram_tier == RamTier.TIER_8GB:
        total_budget = min(profile.available_ram_gb * 0.88, 5.0)
        kv_budget = 0.50
        scratch = 0.35
        default_ctx = 4096
        kv_quant = "q8_0"
    elif profile.ram_tier == RamTier.TIER_12_16GB:
        total_budget = min(profile.available_ram_gb * 0.88, 12.0)
        kv_budget = 0.80
        scratch = 0.50
        default_ctx = 4096
        kv_quant = "q8_0"
    elif profile.ram_tier == RamTier.TIER_16GB_PLUS:
        total_budget = profile.available_ram_gb * 0.80
        kv_budget = 1.50
        scratch = 0.75
        default_ctx = 8192
        kv_quant = "q8_0"
    elif profile.ram_tier == RamTier.TIER_32GB:
        total_budget = profile.available_ram_gb * 0.82
        kv_budget = 2.50
        scratch = 1.00
        default_ctx = 16384
        kv_quant = "q8_0"
    else:
        total_budget = profile.available_ram_gb * 0.85
        kv_budget = 4.00
        scratch = 1.50
        default_ctx = 32768
        kv_quant = "q8_0"

    max_vram = max((float(a.vram_gb or 0.0) for a in profile.accelerators), default=0.0)
    if max_vram >= 8.0:
        kv_budget = max(kv_budget, round(min(max_vram * 0.20, 8.0), 2))

    total_budget = round(max(total_budget, 0.5), 2)
    os_reserved = round(max(profile.total_ram_gb - total_budget, 0.0), 2)
    active_weights = round(max(total_budget - kv_budget - scratch, 0.3), 2)

    if profile.memory_channels == 1:
        warnings.append(
            "Single-channel RAM detected: sequential memory bandwidth and tok/s are roughly "
            "halved compared to dual-channel."
        )
    if profile.storage_class == StorageClass.HDD:
        warnings.append(
            "Mechanical HDD detected: avoid large MoE disk streaming; prefer RAM-resident "
            "Tier A ternary or compact dense models."
        )
    elif profile.storage_class == StorageClass.SATA_SSD:
        warnings.append(
            "SATA SSD detected: MoE cold-expert cache misses may stall generation compared to NVMe."
        )
    if profile.ram_tier == RamTier.TIER_4GB and profile.available_ram_gb < 1.8:
        warnings.append(
            "Less than 1.8 GB free RAM on a 4 GB host: close background apps or use "
            "sub-1 GB Tier A models."
        )

    # Host-level capability only; per-model residency policy (nadia-memory) disables mlock for MoE
    # or models exceeding available RAM.
    allow_mlock = (
        profile.os_name == "linux"
        and profile.ram_tier != RamTier.TIER_4GB
        and profile.available_ram_gb >= 3.5
    )

    return MemoryBudget(
        ram_tier=profile.ram_tier,
        os_reserved_gb=os_reserved,
        total_model_budget_gb=total_budget,
        active_weights_gb=active_weights,
        kv_cache_gb=kv_budget,
        static_scratch_gb=scratch,
        default_ctx_tokens=default_ctx,
        kv_quant_default=kv_quant,
        allow_mlock=allow_mlock,
        warnings=warnings,
    )


def _check_linux_swappiness() -> TuningCheckItem:
    path = Path("/proc/sys/vm/swappiness")
    if not path.exists():
        return TuningCheckItem(
            name="vm.swappiness",
            status="info",
            current="unavailable",
            recommended="10",
        )
    try:
        val = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return TuningCheckItem(
            name="vm.swappiness",
            status="info",
            current="unreadable",
            recommended="10",
        )

    if val <= 10:
        return TuningCheckItem(
            name="vm.swappiness",
            status="ok",
            current=str(val),
            recommended="<= 10",
        )
    return TuningCheckItem(
        name="vm.swappiness",
        status="warn",
        current=str(val),
        recommended="10",
        action="sudo sysctl -w vm.swappiness=10",
    )


def _check_linux_memlock() -> TuningCheckItem:
    limits_path = Path("/etc/security/limits.conf")
    if not limits_path.exists():
        return TuningCheckItem(
            name="memlock limit",
            status="info",
            current="limits.conf not found",
            recommended="unlimited",
        )
    try:
        text = limits_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return TuningCheckItem(
            name="memlock limit",
            status="info",
            current="unreadable",
            recommended="unlimited",
        )

    has_soft = bool(re.search(r"^\s*\*\s+soft\s+memlock\s+unlimited", text, re.MULTILINE))
    has_hard = bool(re.search(r"^\s*\*\s+hard\s+memlock\s+unlimited", text, re.MULTILINE))
    if has_soft and has_hard:
        return TuningCheckItem(
            name="memlock limit",
            status="ok",
            current="unlimited (soft & hard)",
            recommended="unlimited",
        )
    return TuningCheckItem(
        name="memlock limit",
        status="warn",
        current="restricted/default",
        recommended="unlimited",
        action=(
            "Add '* soft memlock unlimited' and '* hard memlock unlimited' "
            "to /etc/security/limits.conf (opt-in; verify headroom before locking)."
        ),
    )


def _check_windows_memory() -> list[TuningCheckItem]:
    items: list[TuningCheckItem] = []
    try:
        swap = psutil.swap_memory()
        swap_gb = round(swap.total / (1024**3), 2)
        items.append(
            TuningCheckItem(
                name="Windows pagefile",
                status="ok" if swap_gb >= 2.0 else "warn",
                current=f"{swap_gb} GB allocated ({swap.percent:.1f}% used)",
                recommended=">= 2.0 GB safety pagefile (keep active weights inside RAM)",
                action=(
                    None
                    if swap_gb >= 2.0
                    else "Ensure a system-managed pagefile is enabled in Advanced System Settings."
                ),
            )
        )
    except (RuntimeError, OSError):
        items.append(
            TuningCheckItem(
                name="Windows pagefile",
                status="info",
                current="unavailable (performance counters disabled)",
                recommended=">= 2.0 GB safety pagefile (keep active weights inside RAM)",
            )
        )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-MMAgent).MemoryCompression"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            state = out.stdout.strip()
            items.append(
                TuningCheckItem(
                    name="Memory compression",
                    status="info",
                    current=f"enabled={state}",
                    recommended="keep enabled on 4-8 GB systems; monitor CPU overhead under load",
                )
            )
    except (OSError, subprocess.SubprocessError):
        pass

    items.append(
        TuningCheckItem(
            name="Power plan",
            status="info",
            current="manual check",
            recommended="High Performance / Best Performance when plugged in to avoid throttling",
            action="powercfg /getactivescheme",
        )
    )
    return items


def audit_os_tuning(profile: HardwareProfile) -> TuningReport:
    items: list[TuningCheckItem] = []
    if profile.os_name == "linux":
        items.append(_check_linux_swappiness())
        items.append(_check_linux_memlock())
    elif profile.os_name == "windows":
        items.extend(_check_windows_memory())
    elif profile.os_name == "macos":
        items.append(
            TuningCheckItem(
                name="macOS unified memory & Metal",
                status="ok",
                current="managed automatically by macOS",
                recommended="use mmap + Metal (-ngl 99 on Apple Silicon); skip Linux swappiness",
            )
        )
    else:
        items.append(
            TuningCheckItem(
                name="OS tuning",
                status="info",
                current=profile.os_name,
                recommended="No automated tuning rules for this OS",
            )
        )

    if profile.memory_channels == 1:
        items.append(
            TuningCheckItem(
                name="RAM channel topology",
                status="warn",
                current="single-channel",
                recommended="dual-channel (2 matching DIMMs)",
                action="Populate a second RAM slot if available to ~2x CPU token speed.",
            )
        )

    all_ok = all(item.status != "warn" for item in items)
    return TuningReport(os_name=profile.os_name, items=items, all_ok=all_ok)


def apply_linux_tuning(dry_run: bool = True) -> list[str]:
    cmds = ["sysctl -w vm.swappiness=10"]
    if dry_run or os.name != "posix":
        return cmds

    executed: list[str] = []
    for cmd in cmds:
        proc = subprocess.run(cmd.split(), capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            executed.append(f"OK: {cmd}")
        else:
            err = proc.stderr.strip() or "permission denied (try running with sudo)"
            executed.append(f"FAILED: {cmd} ({err})")
    return executed
