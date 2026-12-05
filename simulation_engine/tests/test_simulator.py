"""Tests for CNCdigitalTwin, what-if simulator, scenario comparison, and API wrappers."""

from __future__ import annotations

import json
import math

import pytest

from simulation_engine import (
    CNCdigitalTwin,
    MachineConstraints,
    MachiningInput,
    compare_scenarios,
    run_what_if_simulation,
    simulate_machine,
    simulate_what_if,
)


def _baseline_dict(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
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
    data.update(overrides)
    return data


def test_digital_twin_preserves_baseline_and_resets_properly() -> None:
    baseline = MachiningInput(**_baseline_dict())
    constraints = MachineConstraints(
        machine_max_spindle_speed_rpm=3800,
        machine_max_feed_rate_mm_min=800,
    )
    twin = CNCdigitalTwin(baseline, constraints=constraints)

    # Evaluate a what-if proposal without mutating baseline or current
    what_if = twin.propose_parameters(spindle_speed_rpm=3500, feed_rate_mm_min=600)
    assert twin.baseline_config.spindle_speed_rpm == 3000
    assert twin.baseline_config.feed_rate_mm_min == 500
    assert twin.current_config.spindle_speed_rpm == 3000
    assert what_if.proposed_configuration.spindle_speed_rpm == 3500

    # Apply a new configuration -> current changes, baseline MUST remain unchanged
    applied_sim = twin.apply_configuration(what_if.proposed_configuration)
    assert applied_sim.metrics.material_removal_rate_mm3_min.value == pytest.approx(6000.0)
    assert twin.current_config.spindle_speed_rpm == 3500
    assert twin.baseline_config.spindle_speed_rpm == 3000
    assert twin.baseline_config.feed_rate_mm_min == 500

    # Reset restores current to baseline
    restored = twin.reset_to_baseline()
    assert restored == twin.baseline_config
    assert twin.current_config.spindle_speed_rpm == 3000
    assert twin.current_config.feed_rate_mm_min == 500


def test_what_if_simulation_deltas_and_unmodelled_disclaimer() -> None:
    baseline = _baseline_dict(specific_cutting_energy_j_mm3=0.8)
    proposed = _baseline_dict(
        spindle_speed_rpm=3600,
        feed_rate_mm_min=600,
        specific_cutting_energy_j_mm3=0.8,
    )
    result = run_what_if_simulation(baseline, proposed)

    # Vc: 30*pi -> 36*pi (+20%)
    vc_delta = result.differences["cutting_speed_m_min"]
    assert vc_delta.baseline_value == pytest.approx(30.0 * math.pi, rel=1e-12)
    assert vc_delta.proposed_value == pytest.approx(36.0 * math.pi, rel=1e-12)
    assert vc_delta.absolute_difference == pytest.approx(6.0 * math.pi, rel=1e-12)
    assert vc_delta.percentage_difference == pytest.approx(20.0, rel=1e-12)
    assert vc_delta.direction == "increased"

    # MRR: 5000 -> 6000 (+1000, +20%)
    mrr_delta = result.differences["material_removal_rate_mm3_min"]
    assert mrr_delta.absolute_difference == pytest.approx(1000.0, rel=1e-12)
    assert mrr_delta.percentage_difference == pytest.approx(20.0, rel=1e-12)

    # Idealized time: 10 min -> 50000 / 6000 = 8.3333... min (-16.6667%)
    time_delta = result.differences["idealized_material_removal_time_min"]
    assert time_delta.baseline_value == pytest.approx(10.0, rel=1e-12)
    assert time_delta.proposed_value == pytest.approx(50000.0 / 6000.0, rel=1e-12)
    assert time_delta.absolute_difference == pytest.approx(-10.0 / 6.0, rel=1e-12)
    assert time_delta.percentage_difference == pytest.approx(-100.0 / 6.0, rel=1e-12)
    assert time_delta.direction == "decreased"

    # fz: 500/(3000*4) = 1/24; 600/(3600*4) = 1/24 (unchanged)
    fz_delta = result.differences["feed_per_tooth_mm"]
    assert fz_delta.direction == "unchanged"
    assert fz_delta.absolute_difference == pytest.approx(0.0, abs=1e-12)

    # Unmodelled disclaimer must explicitly avoid claiming thermal/vibration/wear prediction
    notice_lower = result.unmodelled_phenomena_notice.lower()
    assert "could not be accurately predicted" in notice_lower
    assert "no synthetic or fabricated values" in notice_lower


def test_scenario_comparison_feasible_winners_and_no_unrequested_best_claim() -> None:
    baseline = _baseline_dict()
    constraints = MachineConstraints(machine_max_spindle_speed_rpm=3800)
    scenarios = [
        {"name": "Scenario A", "spindle_speed_rpm": 3000, "feed_rate_mm_min": 500},
        {"name": "Scenario B", "spindle_speed_rpm": 3500, "feed_rate_mm_min": 600},
        {"name": "Scenario C", "spindle_speed_rpm": 4000, "feed_rate_mm_min": 700},
    ]

    report = compare_scenarios(baseline, scenarios, constraints=constraints)
    json.dumps(report)  # Strictly JSON-serializable

    # Baseline must not be mutated
    assert baseline["spindle_speed_rpm"] == 3000

    assert report["feasible_scenarios"] == ["Scenario A", "Scenario B"]
    assert report["infeasible_scenarios"] == ["Scenario C"]

    # Scenario C has higher raw MRR (7000) but violates max RPM (4000 > 3800),
    # so Scenario B must win among feasible scenarios.
    assert report["highest_mrr_feasible"]["primary_scenario"] == "Scenario B"
    assert report["highest_mrr_feasible"]["value"] == pytest.approx(6000.0, rel=1e-12)

    assert (
        report["lowest_idealized_machining_time_feasible"]["primary_scenario"]
        == "Scenario B"
    )
    assert report["lowest_idealized_machining_time_feasible"]["value"] == pytest.approx(
        50000.0 / 6000.0, rel=1e-12
    )

    # Must not declare safest or best overall without explicit objective
    assert report["explicit_objective_selection"]["primary_scenario"] is None
    assert "safest" in report["overall_recommendation_note"].lower()
    assert "best overall" in report["overall_recommendation_note"].lower()


def test_scenario_comparison_explicit_objective_and_all_infeasible() -> None:
    baseline = _baseline_dict()
    tight_constraints = MachineConstraints(machine_max_spindle_speed_rpm=2500)
    scenarios = {
        "Scenario A": {"spindle_speed_rpm": 3000, "feed_rate_mm_min": 500},
        "Scenario B": {"spindle_speed_rpm": 3500, "feed_rate_mm_min": 600},
    }
    report = compare_scenarios(
        baseline,
        scenarios,
        constraints=tight_constraints,
        objective="maximize_mrr",
    )
    assert report["feasible_scenarios"] == []
    assert report["highest_mrr_feasible"]["primary_scenario"] is None
    assert report["explicit_objective_selection"]["primary_scenario"] is None


def test_public_api_functions_return_json_serializable_dicts() -> None:
    payload = _baseline_dict()
    single = simulate_machine(payload)
    what_if = simulate_what_if(payload, _baseline_dict(feed_rate_mm_min=650))

    assert isinstance(single, dict)
    assert isinstance(what_if, dict)
    # Round-trip JSON serialization must succeed with zero custom encoders
    assert json.loads(json.dumps(single))["metrics"]["cutting_speed_m_min"]["value"] == pytest.approx(
        30.0 * math.pi, rel=1e-12
    )
    assert json.loads(json.dumps(what_if))["differences"]["material_removal_rate_mm3_min"][
        "percentage_difference"
    ] == pytest.approx(30.0, rel=1e-12)
