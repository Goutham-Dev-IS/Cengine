"""Tests for input validation and CNC machine/tooling constraint checks."""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from simulation_engine import (
    MachineConstraints,
    MachiningInput,
    run_single_simulation,
    validate_machine_configuration,
)


def _valid_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "spindle_speed_rpm": 3000,
        "feed_rate_mm_min": 500,
        "cutting_depth_mm": 2,
        "cutting_width_mm": 5,
        "tool_diameter_mm": 10,
        "number_of_flutes": 4,
        "workpiece_material": "Aluminium",
        "tool_material": "Carbide",
        "workpiece_length_mm": 100,
        "workpiece_width_mm": 50,
        "workpiece_depth_mm": 10,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("spindle_speed_rpm", 0),
        ("spindle_speed_rpm", -1200),
        ("spindle_speed_rpm", float("nan")),
        ("spindle_speed_rpm", float("inf")),
        ("spindle_speed_rpm", True),
        ("feed_rate_mm_min", -10),
        ("cutting_depth_mm", 0),
        ("cutting_width_mm", -1.5),
        ("tool_diameter_mm", 0),
        ("number_of_flutes", 0),
        ("number_of_flutes", -2),
        ("number_of_flutes", 2.5),
        ("number_of_flutes", False),
        ("workpiece_material", "   "),
        ("tool_material", ""),
        ("workpiece_length_mm", -50),
        ("specific_cutting_energy_j_mm3", 0),
        ("taylor_exponent_n", 1.0),
        ("spindle_drive_efficiency", 1.2),
    ],
)
def test_invalid_inputs_raise_validation_error(field: str, bad_value: object) -> None:
    with pytest.raises(ValidationError):
        MachiningInput(**_valid_payload(**{field: bad_value}))


def test_physically_inconsistent_dimensions_rejected() -> None:
    # Radial cutting width ae > tool diameter D is physically impossible in a single pass
    with pytest.raises(ValidationError, match="cannot exceed tool diameter"):
        MachiningInput(**_valid_payload(cutting_width_mm=12, tool_diameter_mm=10))

    # Minimum chip load exceeding maximum chip load
    with pytest.raises(ValidationError, match="tool_min_feed_per_tooth_mm"):
        MachiningInput(
            **_valid_payload(
                tool_min_feed_per_tooth_mm=0.10,
                tool_max_feed_per_tooth_mm=0.05,
            )
        )


def test_validate_machine_configuration_preserves_invalid_inputs_without_mutation() -> None:
    bad = _valid_payload(spindle_speed_rpm=-500, cutting_width_mm=15, tool_diameter_mm=10)
    snapshot = dict(bad)

    report = validate_machine_configuration(bad)
    json.dumps(report)  # Must be JSON-serializable

    assert bad == snapshot  # Never silently altered
    assert report["schema_valid"] is False
    assert report["is_feasible"] is False
    assert len(report["validation_errors"]) >= 1
    violation_codes = {v["code"] for v in report["constraint_violations"]}
    assert "NON_POSITIVE_DIMENSION" in violation_codes
    assert "RADIAL_WIDTH_EXCEEDS_TOOL_DIAMETER" in violation_codes


def test_machine_and_tool_constraint_violations() -> None:
    # For N=3000, D=10, Z=4, F=500, ap=2, ae=5, uc=2.0:
    # Vc = 30*pi = 94.2478 m/min; fz = 0.04167 mm/tooth
    # MRR = 5000 mm^3/min = 83.3333 mm^3/s; P = 166.6667 W = 0.1667 kW
    cfg = MachiningInput(
        **_valid_payload(
            specific_cutting_energy_j_mm3=2.0,
            machine_max_spindle_speed_rpm=2500,
            machine_max_feed_rate_mm_min=450,
            tool_max_cutting_speed_m_min=80.0,
            machine_max_power_kw=0.15,
            tool_min_feed_per_tooth_mm=0.05,
        )
    )
    sim = run_single_simulation(cfg)
    assert sim.is_feasible is False

    codes = {v.code for v in sim.constraint_violations}
    assert codes == {
        "MAX_SPINDLE_SPEED_EXCEEDED",
        "MAX_FEED_RATE_EXCEEDED",
        "MAX_TOOL_CUTTING_SPEED_EXCEEDED",
        "MAX_MACHINE_POWER_EXCEEDED",
        "MIN_FEED_PER_TOOTH_VIOLATED",
    }


def test_upper_feed_per_tooth_and_flute_length_constraints() -> None:
    # fz = 1200 / (2000 * 2) = 0.30 mm/tooth > 0.15 limit
    cfg = MachiningInput(
        **_valid_payload(
            spindle_speed_rpm=2000,
            feed_rate_mm_min=1200,
            number_of_flutes=2,
            cutting_depth_mm=18,
            workpiece_depth_mm=10,
            tool_max_feed_per_tooth_mm=0.15,
            tool_flute_length_mm=12.0,
        )
    )
    sim = run_single_simulation(cfg)
    assert sim.is_feasible is False
    violation_codes = {v.code for v in sim.constraint_violations}
    assert "MAX_FEED_PER_TOOTH_EXCEEDED" in violation_codes
    assert "MAX_TOOL_FLUTE_DEPTH_EXCEEDED" in violation_codes

    warning_codes = {w.code for w in sim.engineering_warnings}
    assert "AXIAL_DEPTH_EXCEEDS_WORKPIECE_DEPTH" in warning_codes


def test_power_limit_without_specific_cutting_energy_emits_warning() -> None:
    cfg = MachiningInput(**_valid_payload(machine_max_power_kw=5.0))
    sim = run_single_simulation(cfg)
    assert sim.is_feasible is True  # No proven violation, but warning must be raised
    warning_codes = {w.code for w in sim.engineering_warnings}
    assert "POWER_LIMIT_UNVERIFIABLE" in warning_codes
    assert any(m.parameter == "specific_cutting_energy_j_mm3" for m in sim.missing_parameters)


def test_exact_boundary_limits_are_feasible() -> None:
    # Vc = 30 * pi; exact limits should pass without violations
    cfg = MachiningInput(
        **_valid_payload(
            specific_cutting_energy_j_mm3=1.2,
            machine_max_spindle_speed_rpm=3000,
            machine_max_feed_rate_mm_min=500,
            tool_max_cutting_speed_m_min=30.0 * math.pi,
            machine_max_power_kw=0.1,  # 5000/60 * 1.2 / 1000 = 0.1 kW exact
            tool_min_feed_per_tooth_mm=1.0 / 24.0,
            tool_max_feed_per_tooth_mm=0.1,
        )
    )
    constraints = MachineConstraints(machine_max_spindle_speed_rpm=3000)
    report = validate_machine_configuration(cfg, constraints=constraints)
    assert report["schema_valid"] is True
    assert report["is_feasible"] is True
    assert report["constraint_violations"] == []


def test_tiny_real_limit_overage_is_flagged() -> None:
    cfg = MachiningInput(**_valid_payload(machine_max_spindle_speed_rpm=2999.999))
    report = validate_machine_configuration(cfg)
    assert report["is_feasible"] is False
    assert report["constraint_violations"][0]["code"] == "MAX_SPINDLE_SPEED_EXCEEDED"

