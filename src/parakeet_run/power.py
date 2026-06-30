"""Local power-source detection helpers for benchmark metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_POWER_SUPPLY_ROOT = Path("/sys/class/power_supply")
_CPU0_SCALING_GOVERNOR = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
_PLATFORM_PROFILE = Path("/sys/firmware/acpi/platform_profile")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def detect_system_power_context(
    *,
    cpu0_scaling_governor_path: Path = _CPU0_SCALING_GOVERNOR,
    platform_profile_path: Path = _PLATFORM_PROFILE,
) -> dict[str, str | None]:
    """Return best-effort OS power policy context for benchmark metadata."""

    return {
        "cpu_scaling_governor": _read_text(cpu0_scaling_governor_path),
        "platform_profile": _read_text(platform_profile_path),
    }


def detect_power_status(power_supply_root: Path = _POWER_SUPPLY_ROOT) -> dict[str, Any]:
    """Return best-effort AC/battery state from Linux power_supply sysfs.

    ``power_source`` is one of ``"ac"``, ``"battery"``, or ``"unknown"``.
    """

    supplies: list[dict[str, str | None]] = []
    if power_supply_root.exists():
        for supply in sorted(power_supply_root.iterdir()):
            supply_type = _read_text(supply / "type")
            if supply_type is None:
                continue
            supplies.append(
                {
                    "name": supply.name,
                    "type": supply_type,
                    "online": _read_text(supply / "online"),
                    "status": _read_text(supply / "status"),
                    "capacity": _read_text(supply / "capacity"),
                }
            )

    mains_online = any(
        supply["type"] in {"Mains", "AC", "USB", "USB_C"} and supply.get("online") == "1" for supply in supplies
    )
    battery_discharging = any(
        supply["type"] == "Battery" and supply.get("status") == "Discharging" for supply in supplies
    )
    battery_present = any(supply["type"] == "Battery" for supply in supplies)

    if mains_online:
        power_source = "ac"
    elif battery_discharging or battery_present:
        power_source = "battery"
    else:
        power_source = "unknown"

    return {
        "power_source": power_source,
        "power_supplies": supplies,
    }
