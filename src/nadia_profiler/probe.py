"""Cross-platform (Linux & Windows) hardware probe with unit-testable parsers."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

import psutil

from nadia_profiler.models import (
    AcceleratorInfo,
    AcceleratorKind,
    HardwareProfile,
    RamTier,
    SimdCapabilities,
    StorageClass,
)

_SUBPROCESS_TIMEOUT = 3.0


def classify_ram_tier(total_ram_gb: float) -> RamTier:
    if total_ram_gb <= 6.0:
        return RamTier.TIER_4GB
    if total_ram_gb <= 10.5:
        return RamTier.TIER_8GB
    if total_ram_gb <= 18.5:
        return RamTier.TIER_12_16GB
    if total_ram_gb <= 28.0:
        return RamTier.TIER_16GB_PLUS
    if total_ram_gb <= 56.0:
        return RamTier.TIER_32GB
    return RamTier.TIER_64GB_PLUS


def estimate_bandwidth_gbps(
    ram_tier: RamTier,
    memory_channels: int | None,
    speed_mhz: int | None = None,
) -> float:
    channels = memory_channels if memory_channels and memory_channels > 0 else 1
    if speed_mhz and speed_mhz > 0:
        theoretical = (speed_mhz * 8.0 / 1000.0) * channels
        return round(max(theoretical * 0.78, 4.0), 1)

    dual_baseline = {
        RamTier.TIER_4GB: 24.0,
        RamTier.TIER_8GB: 36.0,
        RamTier.TIER_12_16GB: 42.0,
        RamTier.TIER_16GB_PLUS: 60.0,
        RamTier.TIER_32GB: 75.0,
        RamTier.TIER_64GB_PLUS: 95.0,
    }[ram_tier]

    if channels == 1:
        return round(dual_baseline * 0.5, 1)
    if channels >= 4:
        return round(dual_baseline * 1.8, 1)
    return round(dual_baseline, 1)


def parse_proc_cpuinfo(text: str) -> SimdCapabilities:
    flags: set[str] = set()
    for line in text.splitlines():
        if line.lower().startswith(("flags", "features")) and ":" in line:
            _, value = line.split(":", 1)
            flags.update(value.strip().lower().split())

    return SimdCapabilities(
        avx512f="avx512f" in flags,
        avx512_vnni="avx512_vnni" in flags,
        avx512_vbmi="avx512_vbmi" in flags,
        avx2="avx2" in flags,
        avx_vnni="avx_vnni" in flags,
        fma="fma" in flags,
        neon=("asimd" in flags) or ("neon" in flags),
        dotprod=("asimddp" in flags) or ("dotprod" in flags),
        i8mm="i8mm" in flags,
    )


def parse_win_physical_memory_json(raw_json: str) -> tuple[int | None, int | None]:
    if not raw_json.strip():
        return None, None
    data = json.loads(raw_json)
    modules = [data] if isinstance(data, dict) else list(data)
    if not modules:
        return None, None

    speeds: list[int] = []
    locators: set[str] = set()
    for mod in modules:
        if not isinstance(mod, dict):
            continue
        spd = mod.get("ConfiguredClockSpeed") or mod.get("Speed")
        if isinstance(spd, (int, float)) and spd > 0:
            speeds.append(int(spd))
        locator = str(mod.get("DeviceLocator") or mod.get("BankLabel") or "").strip().lower()
        if locator:
            locators.add(locator)

    count = len(modules)
    if count == 1:
        channels = 1
    elif count >= 2:
        channels = 2
    else:
        channels = 2 if len(locators) >= 2 else 1

    speed_mhz = max(speeds) if speeds else None
    return channels, speed_mhz


def parse_win_physical_disk_json(raw_json: str) -> StorageClass:
    if not raw_json.strip():
        return StorageClass.UNKNOWN
    data = json.loads(raw_json)
    disks = [data] if isinstance(data, dict) else list(data)
    classes: list[StorageClass] = []
    for disk in disks:
        if not isinstance(disk, dict):
            continue
        bus = str(disk.get("BusType", "")).upper()
        media = str(disk.get("MediaType", "")).upper()
        if bus in {"NVME", "17"}:
            classes.append(StorageClass.NVME)
        elif media in {"SSD", "4"}:
            classes.append(StorageClass.SATA_SSD)
        elif media in {"HDD", "3"}:
            classes.append(StorageClass.HDD)

    for candidate in (StorageClass.NVME, StorageClass.SATA_SSD, StorageClass.HDD):
        if candidate in classes:
            return candidate
    return StorageClass.UNKNOWN


def parse_linux_storage(dev_name: str, rotational: str | None) -> StorageClass:
    name = dev_name.strip().lower()
    if name.startswith("nvme"):
        return StorageClass.NVME
    if rotational is not None:
        val = rotational.strip()
        if val == "0":
            return StorageClass.SATA_SSD
        if val == "1":
            return StorageClass.HDD
    return StorageClass.UNKNOWN


def parse_linux_sysfs_uevent(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines from a Linux sysfs uevent file."""
    info: dict[str, str] = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip().upper()
        if key:
            info[key] = v.strip()
    return info


def classify_linux_drm_device(dev_name: str, uevent_text: str = "") -> AcceleratorInfo:
    """Classify a /dev/dri/renderD* device honestly using sysfs uevent metadata."""
    meta = parse_linux_sysfs_uevent(uevent_text)
    drv = meta.get("DRIVER", "").lower()
    pci_id = meta.get("PCI_ID", "").lower()
    pci_vendor = pci_id.split(":", 1)[0] if ":" in pci_id else ""

    if drv == "amdgpu" or pci_vendor == "1002":
        vendor, label = "amd", "AMD GPU"
    elif drv in {"i915", "xe"} or pci_vendor == "8086":
        vendor, label = "intel", "Intel GPU"
    elif drv in {"nvidia", "nouveau"} or pci_vendor == "10de":
        vendor, label = "nvidia", "NVIDIA GPU"
    else:
        vendor, label = "unknown", "DRM/Vulkan GPU"

    suffix = f" [{pci_id}]" if pci_id else ""
    return AcceleratorInfo(
        kind=AcceleratorKind.VULKAN_IGPU,
        name=f"{label}{suffix} (/dev/dri/{dev_name})",
        vendor=vendor,
    )


def classify_linux_accel_device(dev_name: str, uevent_text: str = "") -> AcceleratorInfo:
    """Classify a /dev/accel/accel* NPU device honestly using sysfs uevent metadata."""
    meta = parse_linux_sysfs_uevent(uevent_text)
    drv = meta.get("DRIVER", "").lower()
    pci_id = meta.get("PCI_ID", "").lower()
    pci_vendor = pci_id.split(":", 1)[0] if ":" in pci_id else ""

    if drv == "amdxdna" or pci_vendor == "1022":
        if pci_id == "1022:1502":
            return AcceleratorInfo(
                kind=AcceleratorKind.AMD_XDNA_NPU,
                name=f"AMD XDNA 1 NPU (Phoenix/Hawk Point) [1022:1502] (/dev/accel/{dev_name})",
                vendor="amd",
                compute_api="xdna1",
                supports_prefill_offload=False,
            )
        if pci_id == "1022:17f0":
            return AcceleratorInfo(
                kind=AcceleratorKind.AMD_XDNA_NPU,
                name=f"AMD XDNA 2 NPU (Strix/Krackan/Halo) [1022:17f0] (/dev/accel/{dev_name})",
                vendor="amd",
                compute_api="xdna2",
                supports_prefill_offload=True,
            )
        suffix = f" [{pci_id}]" if pci_id else ""
        return AcceleratorInfo(
            kind=AcceleratorKind.AMD_XDNA_NPU,
            name=f"AMD XDNA NPU{suffix} (/dev/accel/{dev_name})",
            vendor="amd",
            compute_api="xdna",
            supports_prefill_offload=False,
        )
    elif drv in {"intel_vpu", "ivpu"} or pci_vendor == "8086":
        vendor, label = "intel", "Intel AI Boost NPU"
    else:
        vendor, label = "unknown", "Linux NPU"

    suffix = f" [{pci_id}]" if pci_id else ""
    return AcceleratorInfo(
        kind=AcceleratorKind.OPENVINO_NPU,
        name=f"{label}{suffix} (/dev/accel/{dev_name})",
        vendor=vendor,
    )


def parse_linux_vulkan_summary(summary_text: str) -> list[AcceleratorInfo]:
    """Parse `vulkaninfo --summary` output, ignoring software-only llvmpipe devices."""
    devices: list[AcceleratorInfo] = []
    current_type: str | None = None
    current_name: str | None = None

    def _flush() -> None:
        if not current_name:
            return
        name_l = current_name.lower()
        if "llvmpipe" in name_l or "swiftshader" in name_l or "software" in name_l:
            return
        if current_type == "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU":
            kind = AcceleratorKind.DISCRETE_GPU
        elif current_type == "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU":
            kind = AcceleratorKind.VULKAN_IGPU
        else:
            return
        devices.append(AcceleratorInfo(kind=kind, name=current_name, vendor="vulkan"))

    for line in summary_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("GPU") and stripped.endswith(":"):
            _flush()
            current_type = None
            current_name = None
        elif stripped.startswith("deviceType") and "=" in stripped:
            current_type = stripped.split("=", 1)[1].strip()
        elif stripped.startswith("deviceName") and "=" in stripped:
            current_name = stripped.split("=", 1)[1].strip()
    _flush()
    return devices


def benchmark_memory_bandwidth_gbps(size_mb: int = 32, iterations: int = 6) -> float:
    nbytes = max(4, min(size_mb, 64)) * 1024 * 1024
    src = bytearray(b"\x5a" * nbytes)
    dst = bytearray(nbytes)
    src_view = memoryview(src)
    dst_view = memoryview(dst)

    start = time.perf_counter()
    for _ in range(iterations):
        dst_view[:] = src_view
    elapsed = max(time.perf_counter() - start, 1e-6)
    bytes_transferred = nbytes * iterations * 2
    return round((bytes_transferred / elapsed) / 1e9, 2)


def _run_quiet(cmd: list[str], timeout: float = _SUBPROCESS_TIMEOUT) -> str:
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return completed.stdout.strip() if completed.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_os_name() -> str:
    system = platform.system().lower()
    if system.startswith("win"):
        return "windows"
    if system.startswith("linux"):
        return "linux"
    if system.startswith("darwin"):
        return "macos"
    return "other"


def _detect_simd_windows() -> SimdCapabilities:
    arch = platform.machine().lower()
    if arch in {"arm64", "aarch64"}:
        return SimdCapabilities(neon=True, dotprod=True)

    caps = SimdCapabilities()
    try:
        is_present = ctypes.windll.kernel32.IsProcessorFeaturePresent  # type: ignore[attr-defined]
        caps.avx2 = bool(is_present(40))
        caps.avx512f = bool(is_present(41))
        caps.fma = caps.avx2
    except (AttributeError, OSError):
        if "amd64" in arch or "x86_64" in arch:
            caps.avx2 = True
            caps.fma = True
    return caps


def parse_macos_sysctl(text: str) -> dict[str, object]:
    """Parse key:value output from `sysctl` on macOS into hardware fields."""
    raw: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            raw[k.strip().lower()] = v.strip()
    cpu_model = raw.get("machdep.cpu.brand_string") or "Apple CPU"
    is_arm64 = raw.get("hw.optional.arm64") == "1" or "apple" in cpu_model.lower()
    phys = int(raw["hw.physicalcpu"]) if raw.get("hw.physicalcpu", "").isdigit() else 1
    logi = int(raw["hw.logicalcpu"]) if raw.get("hw.logicalcpu", "").isdigit() else phys
    mem_bytes = int(raw["hw.memsize"]) if raw.get("hw.memsize", "").isdigit() else 0
    total_ram_gb = round(mem_bytes / (1024**3), 2) if mem_bytes > 0 else 0.0
    simd = (
        SimdCapabilities(neon=True, dotprod=True, i8mm=True)
        if is_arm64
        else SimdCapabilities(avx2=True, fma=True)
    )
    return {
        "cpu_model": cpu_model,
        "physical_cores": max(phys, 1),
        "logical_cores": max(logi, max(phys, 1)),
        "total_ram_gb": total_ram_gb,
        "is_apple_silicon": is_arm64,
        "simd": simd,
    }


def parse_macos_system_profiler_gpu(raw_json: str) -> list[AcceleratorInfo]:
    """Parse `system_profiler SPDisplaysDataType -json` output into Metal/ANE accelerators."""
    if not raw_json.strip():
        return []
    data = json.loads(raw_json)
    displays = data.get("SPDisplaysDataType") if isinstance(data, dict) else []
    if not isinstance(displays, list):
        return []
    found: list[AcceleratorInfo] = []
    has_apple_soc = False
    for item in displays:
        if not isinstance(item, dict):
            continue
        model = str(item.get("sppci_model") or "Apple GPU").strip()
        vendor = str(item.get("spdisplays_vendor") or "apple").strip()
        cores = item.get("sppci_cores") or item.get("spdisplays_mtlgpucore")
        label = f"{model} ({cores} cores)" if cores else model
        model_l = model.lower()
        if "apple" in model_l or "apple" in vendor.lower():
            has_apple_soc = True
            found.append(
                AcceleratorInfo(
                    kind=AcceleratorKind.APPLE_METAL,
                    name=label,
                    vendor="apple",
                    supports_prefill_offload=True,
                    compute_api="metal",
                )
            )
        else:
            found.append(
                AcceleratorInfo(
                    kind=AcceleratorKind.DISCRETE_GPU,
                    name=label,
                    vendor=vendor,
                    supports_prefill_offload=True,
                    compute_api="metal",
                )
            )
    if has_apple_soc:
        found.append(
            AcceleratorInfo(
                kind=AcceleratorKind.APPLE_ANE,
                name="Apple Neural Engine",
                vendor="apple",
                supports_prefill_offload=True,
                compute_api="coreml",
            )
        )
    return found


def _detect_cpu_model(os_name: str) -> str:
    if os_name == "linux":
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif os_name == "windows":
        out = _run_quiet(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ]
        )
        if out:
            return out.strip()
    elif os_name == "macos":
        out = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out.strip()
    return platform.processor() or platform.machine() or "unknown"


def _detect_simd(os_name: str) -> SimdCapabilities:
    if os_name == "linux":
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            return parse_proc_cpuinfo(text)
        except OSError:
            return SimdCapabilities()
    if os_name == "windows":
        return _detect_simd_windows()
    arch = platform.machine().lower()
    if os_name == "macos" and arch in {"arm64", "aarch64"}:
        return SimdCapabilities(neon=True, dotprod=True, i8mm=True)
    if arch in {"arm64", "aarch64"}:
        return SimdCapabilities(neon=True, dotprod=True)
    return SimdCapabilities()


def _detect_memory_topology(os_name: str) -> tuple[int | None, int | None]:
    if os_name == "windows":
        out = _run_quiet(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_PhysicalMemory | "
                "Select-Object ConfiguredClockSpeed,Speed,DeviceLocator,BankLabel | "
                "ConvertTo-Json -Compress",
            ]
        )
        if out:
            try:
                return parse_win_physical_memory_json(out)
            except (json.JSONDecodeError, ValueError):
                return None, None
    elif os_name == "linux":
        out = _run_quiet(["dmidecode", "-t", "memory"])
        if out:
            sizes = re.findall(r"^\s*Size:\s*(\d+)\s*(?:MB|GB)", out, flags=re.MULTILINE)
            speeds = re.findall(
                r"Configured Memory Speed:\s*(\d+)\s*MT/s", out, flags=re.MULTILINE
            )
            if not speeds:
                speeds = re.findall(r"Speed:\s*(\d+)\s*MT/s", out, flags=re.MULTILINE)
            channels = 1 if len(sizes) == 1 else (2 if len(sizes) >= 2 else None)
            speed_mhz = max((int(s) for s in speeds), default=None)
            return channels, speed_mhz
    return None, None


def _detect_storage_class(os_name: str, target_dir: Path) -> StorageClass:
    if os_name == "windows":
        drive_letter = target_dir.anchor.rstrip("\\/:").upper()
        cmd = "Get-PhysicalDisk | Select-Object BusType,MediaType | ConvertTo-Json -Compress"
        if drive_letter:
            cmd = (
                f"$p = Get-Partition -DriveLetter '{drive_letter}' -ErrorAction SilentlyContinue; "
                "if ($p) { Get-PhysicalDisk -DeviceNumber $p.DiskNumber | "
                "Select-Object BusType,MediaType | ConvertTo-Json -Compress } "
                "else { Get-PhysicalDisk | Select-Object BusType,MediaType | "
                "ConvertTo-Json -Compress }"
            )
        out = _run_quiet(["powershell", "-NoProfile", "-Command", cmd])
        if out:
            try:
                return parse_win_physical_disk_json(out)
            except (json.JSONDecodeError, ValueError):
                return StorageClass.UNKNOWN
    elif os_name == "linux":
        sys_block = Path("/sys/block")
        if sys_block.exists():
            classes: list[StorageClass] = []
            for entry in sys_block.iterdir():
                name = entry.name
                if name.startswith(("loop", "ram", "dm-", "sr")):
                    continue
                rot_path = entry / "queue" / "rotational"
                rot_val = (
                    rot_path.read_text(encoding="utf-8").strip() if rot_path.exists() else None
                )
                classes.append(parse_linux_storage(name, rot_val))
            for candidate in (StorageClass.NVME, StorageClass.SATA_SSD, StorageClass.HDD):
                if candidate in classes:
                    return candidate
    return StorageClass.UNKNOWN


def parse_win_compute_accelerators_json(raw_json: str) -> list[AcceleratorInfo]:
    """Parse Windows ComputeAccelerator PnP JSON into NPU AcceleratorInfo entries."""
    if not raw_json.strip():
        return []
    data = json.loads(raw_json)
    items = [data] if isinstance(data, dict) else list(data)
    found: list[AcceleratorInfo] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("FriendlyName") or item.get("Name") or "").strip()
        if not name:
            continue
        name_l = name.lower()
        if "hexagon" in name_l or "snapdragon" in name_l or "qualcomm" in name_l:
            found.append(
                AcceleratorInfo(
                    kind=AcceleratorKind.SNAPDRAGON_NPU,
                    name=name,
                    vendor="qualcomm",
                    supports_prefill_offload=True,
                )
            )
        elif "intel" in name_l or "ai boost" in name_l or "openvino" in name_l:
            found.append(
                AcceleratorInfo(
                    kind=AcceleratorKind.OPENVINO_NPU,
                    name=name,
                    vendor="intel",
                    supports_prefill_offload=True,
                )
            )
    return found


def _detect_accelerators(os_name: str) -> list[AcceleratorInfo]:
    accelerators: list[AcceleratorInfo] = []

    if os_name == "windows":
        has_vulkan = shutil.which("vulkaninfo") is not None or Path(
            os.environ.get("SystemRoot", r"C:\Windows"), "System32", "vulkan-1.dll"
        ).exists()
        out = _run_quiet(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterCompatibility,AdapterRAM | ConvertTo-Json -Compress",
            ]
        )
        if out:
            try:
                raw = json.loads(out)
                items = [raw] if isinstance(raw, dict) else list(raw)
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get("Name") or "GPU").strip()
                    vendor = str(item.get("AdapterCompatibility") or "unknown").strip()
                    raw_vram = item.get("AdapterRAM")
                    vram_gb = None
                    if isinstance(raw_vram, (int, float)) and raw_vram > 0:
                        vram_gb = round(float(raw_vram) / (1024**3), 1)
                    name_l = name.lower()
                    compute_api = ""
                    if any(tok in name_l for tok in ("rtx", "gtx", "rx ", "arc ")):
                        kind = AcceleratorKind.DISCRETE_GPU
                        compute_api = "cuda" if "nvidia" in vendor.lower() or "rtx" in name_l else (
                            "rocm" if "amd" in vendor.lower() or "rx " in name_l else "vulkan"
                        )
                    elif "intel" in name_l or "intel" in vendor.lower():
                        kind = (
                            AcceleratorKind.VULKAN_IGPU
                            if has_vulkan
                            else AcceleratorKind.INTEL_SYCL
                        )
                        compute_api = "vulkan" if has_vulkan else "sycl"
                    elif "adreno" in name_l:
                        kind = AcceleratorKind.VULKAN_IGPU
                        compute_api = "opencl"
                    elif "qualcomm" in vendor.lower() and "npu" in name_l:
                        kind = AcceleratorKind.SNAPDRAGON_NPU
                        compute_api = "qnn"
                    else:
                        kind = AcceleratorKind.VULKAN_IGPU if has_vulkan else AcceleratorKind.NONE
                    if kind != AcceleratorKind.NONE:
                        accelerators.append(
                            AcceleratorInfo(
                                kind=kind,
                                name=name,
                                vendor=vendor,
                                vram_gb=vram_gb,
                                compute_api=compute_api,
                            )
                        )
            except (json.JSONDecodeError, ValueError):
                pass
        elif has_vulkan:
            accelerators.append(
                AcceleratorInfo(
                    kind=AcceleratorKind.VULKAN_IGPU,
                    name="Vulkan-capable GPU",
                    vendor="unknown",
                )
            )
        # Detect dedicated NPUs (e.g. Qualcomm Hexagon HTP, Intel AI Boost) via PnP class.
        npu_out = _run_quiet(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-PnpDevice -Class ComputeAccelerator -Status OK "
                "-ErrorAction SilentlyContinue | "
                "Select-Object FriendlyName,InstanceId | ConvertTo-Json -Compress",
            ],
            timeout=5.0,
        )
        if npu_out:
            try:
                accelerators.extend(parse_win_compute_accelerators_json(npu_out))
            except (json.JSONDecodeError, ValueError):
                pass
    elif os_name == "linux":
        # Verify an actual hardware Vulkan device exists rather than only libvulkan.so.1.
        if shutil.which("vulkaninfo") is not None:
            summary = _run_quiet(["vulkaninfo", "--summary"])
            if summary:
                accelerators.extend(parse_linux_vulkan_summary(summary))
        elif (
            Path("/dev/dri/renderD128").exists()
            and (
                Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists()
                or Path("/usr/lib64/libvulkan.so.1").exists()
                or Path("/usr/lib/aarch64-linux-gnu/libvulkan.so.1").exists()
                or Path("/usr/lib/libvulkan.so.1").exists()
            )
        ):
            uevent_path = Path("/sys/class/drm/renderD128/device/uevent")
            uevent_text = ""
            if uevent_path.exists():
                try:
                    uevent_text = uevent_path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    uevent_text = ""
            accelerators.append(classify_linux_drm_device("renderD128", uevent_text))
        if Path("/dev/accel/accel0").exists():
            accel_uevent = Path("/sys/class/accel/accel0/device/uevent")
            accel_text = ""
            if accel_uevent.exists():
                try:
                    accel_text = accel_uevent.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    accel_text = ""
            accelerators.append(classify_linux_accel_device("accel0", accel_text))
    elif os_name == "macos":
        sp_out = _run_quiet(["system_profiler", "SPDisplaysDataType", "-json"], timeout=5.0)
        if sp_out:
            try:
                accelerators.extend(parse_macos_system_profiler_gpu(sp_out))
            except (json.JSONDecodeError, ValueError):
                pass

    return accelerators


def _parse_win_video_items(raw_video: object, has_vulkan: bool) -> list[AcceleratorInfo]:
    if not raw_video:
        return []
    items = [raw_video] if isinstance(raw_video, dict) else list(raw_video)  # type: ignore[arg-type]
    found: list[AcceleratorInfo] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "GPU").strip()
        vendor = str(item.get("AdapterCompatibility") or "unknown").strip()
        raw_vram = item.get("AdapterRAM")
        vram_gb = None
        if isinstance(raw_vram, (int, float)) and raw_vram > 0:
            vram_gb = round(float(raw_vram) / (1024**3), 1)
        name_l = name.lower()
        compute_api = ""
        if any(tok in name_l for tok in ("rtx", "gtx", "rx ", "arc ")):
            kind = AcceleratorKind.DISCRETE_GPU
            compute_api = (
                "cuda"
                if "nvidia" in vendor.lower() or "rtx" in name_l
                else ("rocm" if "amd" in vendor.lower() or "rx " in name_l else "vulkan")
            )
        elif "intel" in name_l or "intel" in vendor.lower():
            kind = AcceleratorKind.VULKAN_IGPU if has_vulkan else AcceleratorKind.INTEL_SYCL
            compute_api = "vulkan" if has_vulkan else "sycl"
        elif "adreno" in name_l:
            kind = AcceleratorKind.VULKAN_IGPU
            compute_api = "opencl"
        elif "qualcomm" in vendor.lower() and "npu" in name_l:
            kind = AcceleratorKind.SNAPDRAGON_NPU
            compute_api = "qnn"
        else:
            kind = AcceleratorKind.VULKAN_IGPU if has_vulkan else AcceleratorKind.NONE
        if kind != AcceleratorKind.NONE:
            found.append(
                AcceleratorInfo(
                    kind=kind,
                    name=name,
                    vendor=vendor,
                    vram_gb=vram_gb,
                    compute_api=compute_api,
                )
            )
    return found


def parse_win_batched_probe_json(raw_json: str, *, has_vulkan: bool = True) -> dict[str, object]:
    """Parse one-shot batched Windows CIM/PnP JSON into normalized probe fields."""
    if not raw_json.strip():
        return {}
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        return {}
    out: dict[str, object] = {}
    cpu = data.get("cpu")
    if isinstance(cpu, str) and cpu.strip():
        out["cpu_model"] = cpu.strip()
    mem = data.get("memory")
    if mem:
        channels, speed_mhz = parse_win_physical_memory_json(json.dumps(mem))
        out["memory_channels"] = channels
        out["memory_speed_mhz"] = speed_mhz
    disks = data.get("disks")
    if disks:
        out["storage_class"] = parse_win_physical_disk_json(json.dumps(disks))
    accels: list[AcceleratorInfo] = []
    if data.get("video"):
        accels.extend(_parse_win_video_items(data.get("video"), has_vulkan=has_vulkan))
    if data.get("npu"):
        accels.extend(parse_win_compute_accelerators_json(json.dumps(data.get("npu"))))
    out["accelerators"] = accels
    return out


def _probe_windows_batched() -> dict[str, object] | None:
    """Gather Windows CPU/RAM/disk/GPU/NPU metadata in a single PowerShell call."""
    has_vulkan = shutil.which("vulkaninfo") is not None or Path(
        os.environ.get("SystemRoot", r"C:\Windows"), "System32", "vulkan-1.dll"
    ).exists()
    ps_script = (
        "$o = @{ "
        "cpu = (Get-CimInstance Win32_Processor | "
        "Select-Object -First 1 -ExpandProperty Name); "
        "memory = @(Get-CimInstance Win32_PhysicalMemory | "
        "Select-Object ConfiguredClockSpeed,Speed,DeviceLocator,BankLabel); "
        "disks = @(Get-PhysicalDisk -ErrorAction SilentlyContinue | "
        "Select-Object MediaType,BusType,FriendlyName); "
        "video = @(Get-CimInstance Win32_VideoController | "
        "Select-Object Name,AdapterCompatibility,AdapterRAM); "
        "npu = @(Get-PnpDevice -Class ComputeAccelerator -Status OK "
        "-ErrorAction SilentlyContinue | Select-Object FriendlyName,InstanceId) "
        "}; $o | ConvertTo-Json -Compress -Depth 4"
    )
    raw = _run_quiet(["powershell", "-NoProfile", "-Command", ps_script], timeout=8.0)
    if not raw:
        return None
    try:
        return parse_win_batched_probe_json(raw, has_vulkan=has_vulkan)
    except (json.JSONDecodeError, ValueError):
        return None


_PROBE_CACHE: dict[str, object] = {"ts": 0.0, "profile": None}


def clear_probe_cache() -> None:
    """Clear the in-process hardware probe TTL cache."""
    _PROBE_CACHE["ts"] = 0.0
    _PROBE_CACHE["profile"] = None


def probe_hardware_cached(
    ttl_s: float = 30.0,
    *,
    force_refresh: bool = False,
    bench_bw: bool = False,
    target_dir: Path | None = None,
) -> HardwareProfile:
    """Return a cached HardwareProfile within `ttl_s` to avoid repeated shell probes."""
    now = time.monotonic()
    cached = _PROBE_CACHE.get("profile")
    ts = float(_PROBE_CACHE.get("ts") or 0.0)
    if (
        not force_refresh
        and not bench_bw
        and target_dir is None
        and isinstance(cached, HardwareProfile)
        and (now - ts) < ttl_s
    ):
        return cached
    fresh = probe_hardware(bench_bw=bench_bw, target_dir=target_dir)
    if not bench_bw and target_dir is None:
        _PROBE_CACHE["ts"] = now
        _PROBE_CACHE["profile"] = fresh
    return fresh


def probe_hardware(bench_bw: bool = False, target_dir: Path | None = None) -> HardwareProfile:
    os_name = _detect_os_name()
    probe_dir = (target_dir or Path.home()).resolve()
    if not probe_dir.exists():
        probe_dir = Path.cwd()

    vm = psutil.virtual_memory()
    total_ram_gb = round(vm.total / (1024**3), 2)
    available_ram_gb = round(vm.available / (1024**3), 2)
    ram_tier = classify_ram_tier(total_ram_gb)

    win_batched = _probe_windows_batched() if os_name == "windows" else None
    if win_batched is not None:
        channels = win_batched.get("memory_channels")  # type: ignore[assignment]
        speed_mhz = win_batched.get("memory_speed_mhz")  # type: ignore[assignment]
        cpu_model = str(win_batched.get("cpu_model") or "") or _detect_cpu_model(os_name)
        storage_class = (
            win_batched["storage_class"]
            if isinstance(win_batched.get("storage_class"), StorageClass)
            else _detect_storage_class(os_name, probe_dir)
        )
        accelerators = (
            list(win_batched["accelerators"])  # type: ignore[arg-type]
            if isinstance(win_batched.get("accelerators"), list)
            else _detect_accelerators(os_name)
        )
    else:
        channels, speed_mhz = _detect_memory_topology(os_name)
        cpu_model = _detect_cpu_model(os_name)
        storage_class = _detect_storage_class(os_name, probe_dir)
        accelerators = _detect_accelerators(os_name)

    est_bw = estimate_bandwidth_gbps(ram_tier, channels, speed_mhz)
    measured_bw = benchmark_memory_bandwidth_gbps() if bench_bw else None

    physical_cores = psutil.cpu_count(logical=False) or 1
    logical_cores = psutil.cpu_count(logical=True) or physical_cores

    disk_usage = psutil.disk_usage(str(probe_dir))
    free_disk_gb = round(disk_usage.free / (1024**3), 2)

    return HardwareProfile(
        os_name=os_name,  # type: ignore[arg-type]
        arch=platform.machine() or "unknown",
        cpu_model=cpu_model,
        total_ram_gb=total_ram_gb,
        available_ram_gb=available_ram_gb,
        ram_tier=ram_tier,
        memory_channels=channels,
        memory_speed_mhz=speed_mhz,
        est_bandwidth_gbps=est_bw,
        measured_bandwidth_gbps=measured_bw,
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        simd=_detect_simd(os_name),
        storage_class=storage_class,
        free_disk_gb=free_disk_gb,
        accelerators=accelerators,
        is_simulated=False,
    )


def simulate_profile(
    ram_gb: float,
    storage: StorageClass = StorageClass.NVME,
    channels: int = 2,
    simd_level: str = "avx2",
    os_name: str = "linux",
    accelerators: list[AcceleratorInfo] | None = None,
    free_disk_gb: float = 64.0,
    physical_cores: int | None = None,
) -> HardwareProfile:
    tier = classify_ram_tier(ram_gb)
    simd_key = simd_level.strip().lower()
    if simd_key == "avx512":
        simd = SimdCapabilities(
            avx512f=True, avx512_vnni=True, avx512_vbmi=True, avx2=True, fma=True
        )
        arch = "x86_64"
    elif simd_key == "neon":
        simd = SimdCapabilities(neon=True, dotprod=True, i8mm=False)
        arch = "aarch64"
    else:
        simd = SimdCapabilities(avx2=True, fma=True)
        arch = "x86_64"

    available_map = {
        RamTier.TIER_4GB: min(ram_gb * 0.68, 2.7),
        RamTier.TIER_8GB: min(ram_gb * 0.68, 5.4),
        RamTier.TIER_12_16GB: min(ram_gb * 0.78, 12.5),
        RamTier.TIER_16GB_PLUS: ram_gb * 0.80,
        RamTier.TIER_32GB: ram_gb * 0.82,
        RamTier.TIER_64GB_PLUS: ram_gb * 0.85,
    }
    available = round(available_map[tier], 2)
    cores = physical_cores or (2 if tier == RamTier.TIER_4GB else 4)
    os_norm = os_name.lower() if os_name.lower() in {"linux", "windows", "macos"} else "other"

    return HardwareProfile(
        os_name=os_norm,  # type: ignore[arg-type]
        arch=arch,
        cpu_model=f"Simulated {simd.best_label()} CPU ({cores}C)",
        total_ram_gb=round(ram_gb, 2),
        available_ram_gb=available,
        ram_tier=tier,
        memory_channels=channels,
        memory_speed_mhz=None,
        est_bandwidth_gbps=estimate_bandwidth_gbps(tier, channels),
        physical_cores=cores,
        logical_cores=cores * 2,
        simd=simd,
        storage_class=storage,
        free_disk_gb=free_disk_gb,
        accelerators=list(accelerators) if accelerators is not None else [],
        is_simulated=True,
    )


def read_power_thermal() -> dict[str, object]:
    """Read battery/AC and optional CPU thermal sensors safely across OSes."""
    on_ac: bool | None = None
    batt_pct: float | None = None
    temp_c: float | None = None
    src = "unavailable"
    try:
        batt = psutil.sensors_battery()
        if batt is not None:
            on_ac = bool(batt.power_plugged)
            batt_pct = round(float(batt.percent), 1)
    except (AttributeError, NotImplementedError, OSError, RuntimeError):
        pass
    try:
        temps_fn = getattr(psutil, "sensors_temperatures", None)
        if callable(temps_fn):
            temps = temps_fn() or {}
            vals = [
                float(e.current)
                for entries in temps.values()
                for e in entries
                if getattr(e, "current", None) is not None and 0 < float(e.current) < 130
            ]
            if vals:
                temp_c = round(max(vals), 1)
                src = "psutil"
    except (AttributeError, NotImplementedError, OSError, RuntimeError):
        pass
    return {
        "on_ac_power": on_ac,
        "battery_percent": batt_pct,
        "cpu_temp_c": temp_c,
        "thermal_source": src,
    }
