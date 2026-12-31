"""Pydantic data models for hardware probing and memory governance."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RamTier(str, Enum):
    """Hardware RAM envelope tier per the N.A.D.I.A. specification."""

    TIER_4GB = "4gb"
    TIER_8GB = "8gb"
    TIER_12_16GB = "16gb"
    TIER_16GB_PLUS = "16gb+"
    TIER_32GB = "32gb"
    TIER_64GB_PLUS = "64gb+"


class StorageClass(str, Enum):
    """Storage device class affecting MoE expert cold-cache streaming."""

    NVME = "nvme"
    SATA_SSD = "sata_ssd"
    HDD = "hdd"
    UNKNOWN = "unknown"


class AcceleratorKind(str, Enum):
    """Non-CPU chipset accelerators sharing system RAM or providing VRAM."""

    VULKAN_IGPU = "vulkan_igpu"
    INTEL_SYCL = "intel_sycl"
    OPENVINO_NPU = "openvino_npu"
    AMD_XDNA_NPU = "amd_xdna_npu"
    SNAPDRAGON_NPU = "snapdragon_npu"
    APPLE_METAL = "apple_metal"
    APPLE_ANE = "apple_ane"
    DISCRETE_GPU = "discrete_gpu"
    NONE = "none"


class SimdCapabilities(BaseModel):
    """Detected CPU SIMD extensions used for native compilation and kernel choice."""

    avx512f: bool = False
    avx512_vnni: bool = False
    avx512_vbmi: bool = False
    avx2: bool = False
    avx_vnni: bool = False
    fma: bool = False
    neon: bool = False
    dotprod: bool = False
    i8mm: bool = False

    def best_label(self) -> str:
        if self.avx512_vnni and self.avx512_vbmi:
            return "AVX-512 (VNNI+VBMI)"
        if self.avx512f:
            return "AVX-512"
        if self.avx2 and self.avx_vnni:
            return "AVX2+AVX-VNNI"
        if self.avx2:
            return "AVX2"
        if self.neon and self.i8mm:
            return "ARM NEON+i8mm"
        if self.neon and self.dotprod:
            return "ARM NEON+dotprod"
        if self.neon:
            return "ARM NEON"
        return "scalar/generic"

    def has_fast_ternary_simd(self) -> bool:
        return self.avx512f or self.avx2 or self.neon


class AcceleratorInfo(BaseModel):
    """Detected integrated/discrete GPU or NPU accelerator."""

    kind: AcceleratorKind
    name: str
    vendor: str = "unknown"
    supports_prefill_offload: bool = True
    vram_gb: float | None = None
    compute_api: str = ""


class HardwareProfile(BaseModel):
    """Complete snapshot of host hardware capabilities."""

    os_name: Literal["linux", "windows", "macos", "other"]
    arch: str
    cpu_model: str = "unknown"
    total_ram_gb: float = Field(gt=0)
    available_ram_gb: float = Field(ge=0)
    ram_tier: RamTier
    memory_channels: int | None = None
    memory_speed_mhz: int | None = None
    est_bandwidth_gbps: float = Field(gt=0)
    measured_bandwidth_gbps: float | None = None
    physical_cores: int = Field(ge=1)
    logical_cores: int = Field(ge=1)
    simd: SimdCapabilities = Field(default_factory=SimdCapabilities)
    storage_class: StorageClass = StorageClass.UNKNOWN
    free_disk_gb: float = Field(ge=0)
    accelerators: list[AcceleratorInfo] = Field(default_factory=list)
    is_simulated: bool = False


class MemoryBudget(BaseModel):
    """Deterministic memory budget computed by the Layer 1 Memory Governor."""

    ram_tier: RamTier
    os_reserved_gb: float = Field(ge=0)
    total_model_budget_gb: float = Field(ge=0)
    active_weights_gb: float = Field(ge=0)
    kv_cache_gb: float = Field(ge=0)
    static_scratch_gb: float = Field(ge=0)
    default_ctx_tokens: int = Field(ge=512)
    kv_quant_default: str = "q8_0"
    allow_mlock: bool = False
    warnings: list[str] = Field(default_factory=list)


class TuningCheckItem(BaseModel):
    """Single OS tuning verification check."""

    name: str
    status: Literal["ok", "warn", "info"]
    current: str
    recommended: str
    action: str | None = None


class TuningReport(BaseModel):
    """OS-specific memory and swap governance audit report."""

    os_name: str
    items: list[TuningCheckItem] = Field(default_factory=list)
    all_ok: bool = True


class PowerThermalSnapshot(BaseModel):
    """Lightweight battery & thermal telemetry snapshot for edge governor decisions."""

    on_ac_power: bool | None = None
    battery_percent: float | None = None
    cpu_temp_c: float | None = None
    thermal_source: str = "unavailable"
