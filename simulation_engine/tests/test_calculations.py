"""Tests for CNC TwinIQ engineering formulas and value provenance classification."""

from __future__ import annotations

import math
import pytest

from simulation_engine import (
    MachiningInput,
    MetricStatus,
    ValueOrigin,
    calculate_cutting_speed_m_min,
    calculate_cutting_speed_m_s,
    calculate_feed_per_tooth_mm,
    calculate_idealized_material_removal_time_min,
    calculate_machining_time_minutes,
    calculate_material_removal_rate_mm3_min,
    calculate_workpiece_volume_mm3,
    compute_all_metrics,
    estimate_spindle_power_w,
    estimate_spindle_torque_nm,
    estimate_tangential_cutting_force_n,
    estimate_taylor_tool_life_min,
)


def _sample_baseline_input(**overrides: object) -> MachiningInput:
    """Return the Section 12 illustrative configuration with optional overrides."""
    base: dict[str, object] = {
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
    base.update(overrides)
    return MachiningInput(**base)


def test_cutting_speed_calculation() -> None:
    # Independent calculation: Vc = (pi * 10 * 3000) / 1000 = 30 * pi
    vc = calculate_cutting_speed_m_min(tool_diameter_mm=10.0, spindle_speed_rpm=3000.0)
    assert vc == pytest.approx(94.24777960769379, rel=1e-12)

    vc_s = calculate_cutting_speed_m_s(vc)
    assert vc_s == pytest.approx(1.5707963267948966, rel=1e-12)


def test_feed_per_tooth_calculation() -> None:
    # Independent calculation: fz = 500 / (3000 * 4) = 1 / 24
    fz = calculate_feed_per_tooth_mm(
        feed_rate_mm_min=500.0,
        spindle_speed_rpm=3000.0,
        number_of_flutes=4,
    )
    assert fz == pytest.approx(0.041666666666666664, rel=1e-12)


def test_material_removal_rate_calculation() -> None:
    # Independent calculation: MRR = 2 * 5 * 500 = 5000 mm^3/min
    mrr = calculate_material_removal_rate_mm3_min(
        cutting_depth_mm=2.0,
        cutting_width_mm=5.0,
        feed_rate_mm_min=500.0,
    )
    assert mrr == pytest.approx(5000.0, rel=1e-12)


def test_machining_time_straight_and_idealized() -> None:
    # Straight cutting path: L = 250 mm, F = 500 mm/min => 0.5 min (30 s)
    t_min = calculate_machining_time_minutes(path_length_mm=250.0, feed_rate_mm_min=500.0)
    assert t_min == pytest.approx(0.5, rel=1e-12)

    # Idealized volume removal: 100 * 50 * 10 = 50000 mm^3; 50000 / 5000 = 10 min (600 s)
    vol = calculate_workpiece_volume_mm3(100.0, 50.0, 10.0)
    assert vol == pytest.approx(50000.0, rel=1e-12)
    t_ideal = calculate_idealized_material_removal_time_min(vol, 5000.0)
    assert t_ideal == pytest.approx(10.0, rel=1e-12)


def test_power_and_force_estimation_with_independent_values() -> None:
    # Case: D=12, N=4000, F=800, ap=3, ae=6, Z=4, uc=0.75 J/mm^3, eta=0.85, L=200
    # Vc = 48*pi m/min = 0.8*pi m/s; MRR = 14400 mm^3/min = 240 mm^3/s
    # P = 240 * 0.75 = 180 W = 0.18 kW; Ft = 180 / (0.8*pi) = 225 / pi N
    # omega = 2*pi*4000/60 rad/s; Torque = 180 / omega = 0.4297183463481174 N*m
    cfg = _sample_baseline_input(
        spindle_speed_rpm=4000,
        feed_rate_mm_min=800,
        cutting_depth_mm=3,
        cutting_width_mm=6,
        tool_diameter_mm=12,
        number_of_flutes=4,
        cutting_path_length_mm=200,
        specific_cutting_energy_j_mm3=0.75,
        spindle_drive_efficiency=0.85,
    )
    metrics = compute_all_metrics(cfg)

    assert metrics.cutting_speed_m_min.value == pytest.approx(150.79644737231007, rel=1e-12)
    assert metrics.cutting_speed_m_s.value == pytest.approx(2.5132741228718345, rel=1e-12)
    assert metrics.feed_per_tooth_mm.value == pytest.approx(0.05, rel=1e-12)
    assert metrics.material_removal_rate_mm3_min.value == pytest.approx(14400.0, rel=1e-12)
    assert metrics.material_removal_rate_mm3_s.value == pytest.approx(240.0, rel=1e-12)
    assert metrics.straight_path_machining_time_min.value == pytest.approx(0.25, rel=1e-12)
    assert metrics.straight_path_machining_time_sec.value == pytest.approx(15.0, rel=1e-12)
    assert metrics.straight_path_machining_time_min.origin == ValueOrigin.CALCULATED

    assert metrics.spindle_power_w.value == pytest.approx(180.0, rel=1e-12)
    assert metrics.spindle_power_kw.value == pytest.approx(0.18, rel=1e-12)
    assert metrics.spindle_power_kw.origin == ValueOrigin.MODEL_ESTIMATE
    assert metrics.electrical_spindle_input_power_kw.value == pytest.approx(0.18 / 0.85, rel=1e-12)

    assert metrics.tangential_cutting_force_n.value == pytest.approx(225.0 / math.pi, rel=1e-12)
    assert metrics.tangential_cutting_force_n.origin == ValueOrigin.MODEL_ESTIMATE
    assert metrics.spindle_torque_nm.value == pytest.approx(0.4297183463481174, rel=1e-12)


def test_direct_power_force_and_taylor_helpers() -> None:
    p_w = estimate_spindle_power_w(mrr_mm3_s=100.0, specific_cutting_energy_j_mm3=0.8)
    assert p_w == pytest.approx(80.0, rel=1e-12)

    ft = estimate_tangential_cutting_force_n(power_w=80.0, cutting_speed_m_s=2.0)
    assert ft == pytest.approx(40.0, rel=1e-12)

    torque = estimate_spindle_torque_nm(power_w=80.0, spindle_speed_rpm=1000.0)
    assert torque == pytest.approx(80.0 / (2.0 * math.pi * 1000.0 / 60.0), rel=1e-12)

    # Taylor tool life: Vc = 100, C = 400, n = 0.25 => T = (400 / 100)^4 = 256 min
    life = estimate_taylor_tool_life_min(
        cutting_speed_m_min=100.0,
        taylor_constant_c=400.0,
        taylor_exponent_n=0.25,
    )
    assert life == pytest.approx(256.0, rel=1e-12)


def test_section_12_sample_input_marks_missing_values_as_unknown() -> None:
    cfg = _sample_baseline_input()
    metrics = compute_all_metrics(cfg)

    # Calculated values
    assert metrics.cutting_speed_m_min.origin == ValueOrigin.CALCULATED
    assert metrics.cutting_speed_m_min.value == pytest.approx(30.0 * math.pi, rel=1e-12)
    assert metrics.feed_per_tooth_mm.origin == ValueOrigin.CALCULATED
    assert metrics.feed_per_tooth_mm.value == pytest.approx(1.0 / 24.0, rel=1e-12)
    assert metrics.material_removal_rate_mm3_min.origin == ValueOrigin.CALCULATED
    assert metrics.material_removal_rate_mm3_min.value == pytest.approx(5000.0, rel=1e-12)
    assert metrics.workpiece_volume_mm3.value == pytest.approx(50000.0, rel=1e-12)

    # Idealized estimate clearly labeled as model_estimate, not complete CNC cycle time
    assert metrics.idealized_material_removal_time_min.origin == ValueOrigin.MODEL_ESTIMATE
    assert metrics.idealized_material_removal_time_min.value == pytest.approx(10.0, rel=1e-12)
    assert metrics.idealized_material_removal_time_sec.value == pytest.approx(600.0, rel=1e-12)
    assert "not a complete cnc cycle-time prediction" in (
        metrics.idealized_material_removal_time_min.notes or ""
    ).lower()

    # Unsupplied specific cutting energy -> power, force, torque remain unknown (None)
    for missing_metric in (
        metrics.spindle_power_w,
        metrics.spindle_power_kw,
        metrics.tangential_cutting_force_n,
        metrics.spindle_torque_nm,
        metrics.straight_path_machining_time_min,
        metrics.taylor_tool_life_min,
    ):
        assert missing_metric.value is None
        assert missing_metric.origin == ValueOrigin.UNKNOWN
        assert missing_metric.status == MetricStatus.UNAVAILABLE

    # Wear, thermal, vibration remain unmodelled and never predicted without calibration
    for assessment in (
        metrics.tool_wear_assessment,
        metrics.thermal_risk_assessment,
        metrics.vibration_risk_assessment,
    ):
        assert assessment.predicted is False
        assert assessment.estimated_value is None
        assert assessment.origin == ValueOrigin.UNKNOWN
        assert assessment.status == MetricStatus.UNAVAILABLE


def test_calibrated_models_only_run_when_explicitly_supplied() -> None:
    cfg = _sample_baseline_input(
        specific_cutting_energy_j_mm3=0.7,
        taylor_constant_c=300.0,
        taylor_exponent_n=0.25,
        calibrated_thermal_power_limit_kw=0.5,
        calibrated_chatter_depth_limit_mm=4.0,
    )
    metrics = compute_all_metrics(cfg)

    expected_vc = 30.0 * math.pi
    expected_taylor = (300.0 / expected_vc) ** 4.0
    assert metrics.taylor_tool_life_min.value == pytest.approx(expected_taylor, rel=1e-12)
    assert metrics.taylor_tool_life_min.origin == ValueOrigin.MODEL_ESTIMATE
    assert metrics.tool_wear_assessment.predicted is True
    assert metrics.thermal_risk_assessment.predicted is True
    assert metrics.thermal_risk_assessment.risk_level == "within_calibrated_limit"
    assert metrics.vibration_risk_assessment.predicted is True
    assert metrics.vibration_risk_assessment.risk_level == "within_calibrated_limit"
