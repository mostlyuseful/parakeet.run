from __future__ import annotations

from pathlib import Path

from parakeet_run.power import detect_power_status, detect_system_power_context


def _supply(root: Path, name: str, supply_type: str, **values: str) -> None:
    path = root / name
    path.mkdir()
    (path / "type").write_text(supply_type, encoding="utf-8")
    for key, value in values.items():
        (path / key).write_text(value, encoding="utf-8")


def test_detect_power_status_reports_ac_when_mains_online(tmp_path: Path) -> None:
    _supply(tmp_path, "AC", "Mains", online="1")
    _supply(tmp_path, "BAT0", "Battery", status="Charging", capacity="92")

    status = detect_power_status(tmp_path)

    assert status["power_source"] == "ac"
    assert status["power_supplies"][0]["name"] == "AC"


def test_detect_power_status_reports_battery_when_discharging(tmp_path: Path) -> None:
    _supply(tmp_path, "AC", "Mains", online="0")
    _supply(tmp_path, "BAT0", "Battery", status="Discharging", capacity="51")

    status = detect_power_status(tmp_path)

    assert status["power_source"] == "battery"


def test_detect_power_status_reports_unknown_without_sysfs(tmp_path: Path) -> None:
    status = detect_power_status(tmp_path / "missing")

    assert status["power_source"] == "unknown"
    assert status["power_supplies"] == []


def test_detect_system_power_context_reads_governor_and_platform_profile(tmp_path: Path) -> None:
    governor = tmp_path / "scaling_governor"
    governor.write_text("powersave\n", encoding="utf-8")
    profile = tmp_path / "platform_profile"
    profile.write_text("low-power\n", encoding="utf-8")

    context = detect_system_power_context(cpu0_scaling_governor_path=governor, platform_profile_path=profile)

    assert context == {"cpu_scaling_governor": "powersave", "platform_profile": "low-power"}


def test_detect_system_power_context_reports_none_when_unavailable(tmp_path: Path) -> None:
    context = detect_system_power_context(
        cpu0_scaling_governor_path=tmp_path / "missing-governor",
        platform_profile_path=tmp_path / "missing-profile",
    )

    assert context == {"cpu_scaling_governor": None, "platform_profile": None}
