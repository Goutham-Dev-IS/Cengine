"""Illustrative example workflow for CNC TwinIQ simulation engine.

Run from the project root:
    python -m simulation_engine.examples.sample_simulation
"""

from __future__ import annotations

import json
from pprint import pprint

from simulation_engine import (
    CNCdigitalTwin,
    MachineConstraints,
    MachiningInput,
    compare_scenarios,
    simulate_machine,
    validate_machine_configuration,
)


def main() -> None:
    """Demonstrate baseline simulation, what-if analysis, reset, and scenario comparison."""
    # Section 12 illustrative sample configuration (no fabricated energy or tool limits)
    sample_input = {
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

    print("=" * 80)
    print("1. BASELINE SIMULATION (Section 12 Sample Input - Missing Energy & Limits)")
    print("=" * 80)
    baseline_output = simulate_machine(sample_input)
    print(json.dumps(baseline_output["value_classification_summary"], indent=2))
    print("\nKey Metrics:")
    for key in (
        "cutting_speed_m_min",
        "feed_per_tooth_mm",
        "material_removal_rate_mm3_min",
        "single_pass_workpiece_length_time_min",
        "workpiece_volume_mm3",
        "idealized_material_removal_time_min",
        "spindle_power_kw",
        "tangential_cutting_force_n",
    ):
        m = baseline_output["metrics"][key]
        print(f"  - {m['name']}: {m['value']} {m['unit']} [{m['origin']} / {m['status']}]")

    print(f"\nMissing parameters count: {len(baseline_output['missing_parameters'])}")
    print(f"Notice: {baseline_output['unmodelled_phenomena_notice']}")

    print("\n" + "=" * 80)
    print("2. DIGITAL TWIN WHAT-IF & RESET DEMONSTRATION")
    print("=" * 80)
    baseline_model = MachiningInput(**sample_input)
    twin_constraints = MachineConstraints(
        machine_max_spindle_speed_rpm=3800,
        machine_max_feed_rate_mm_min=800,
        tool_max_cutting_speed_m_min=150,
    )
    twin = CNCdigitalTwin(baseline_model, constraints=twin_constraints)

    what_if = twin.propose_parameters(spindle_speed_rpm=3500, feed_rate_mm_min=600)
    print(f"Baseline preserved RPM: {twin.baseline_config.spindle_speed_rpm}")
    print(f"Proposed feasible: {what_if.proposed_is_feasible}")
    mrr_delta = what_if.differences["material_removal_rate_mm3_min"]
    print(
        f"MRR change: {mrr_delta.baseline_value} -> {mrr_delta.proposed_value} "
        f"({mrr_delta.absolute_difference:+.2f} {mrr_delta.unit}, "
        f"{mrr_delta.percentage_difference:+.2f}%)"
    )

    twin.apply_configuration(what_if.proposed_configuration)
    print(f"Current config RPM after apply: {twin.current_config.spindle_speed_rpm}")
    twin.reset_to_baseline()
    print(f"Current config RPM after reset: {twin.current_config.spindle_speed_rpm}")

    print("\n" + "=" * 80)
    print("3. MULTI-SCENARIO COMPARISON (Scenarios A, B, C)")
    print("=" * 80)
    scenarios = [
        {"name": "Scenario A", "spindle_speed_rpm": 3000, "feed_rate_mm_min": 500},
        {"name": "Scenario B", "spindle_speed_rpm": 3500, "feed_rate_mm_min": 600},
        {"name": "Scenario C", "spindle_speed_rpm": 4000, "feed_rate_mm_min": 700},
    ]
    comparison = compare_scenarios(sample_input, scenarios, constraints=twin_constraints)
    print(f"Feasible scenarios: {comparison['feasible_scenarios']}")
    print(f"Infeasible scenarios: {comparison['infeasible_scenarios']}")
    print("Highest MRR (feasible):", comparison["highest_mrr_feasible"])
    print(
        "Lowest idealized time (feasible):",
        comparison["lowest_idealized_machining_time_feasible"],
    )
    print("Overall note:", comparison["overall_recommendation_note"])

    print("\n" + "=" * 80)
    print("4. VALIDATION CHECK ON INVALID INPUT (Never silently altered)")
    print("=" * 80)
    invalid_input = dict(sample_input)
    invalid_input["cutting_width_mm"] = 15  # > tool_diameter_mm (10)
    invalid_input["spindle_speed_rpm"] = -500
    validation = validate_machine_configuration(invalid_input)
    pprint(validation)


if __name__ == "__main__":
    main()
