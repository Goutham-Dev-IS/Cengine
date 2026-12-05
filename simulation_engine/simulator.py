"""Core simulation engine and what-if delta comparison for CNC TwinIQ."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from .calculations import compute_all_metrics
from .constraints import evaluate_constraints, resolve_active_constraints
from .schemas import (
    MachineConstraints,
    MachiningInput,
    MetricDelta,
    MetricStatus,
    MetricValue,
    SimulationMetrics,
    SimulationResult,
    ValueOrigin,
    WhatIfSimulationResult,
)


def _coerce_machining_input(data: MachiningInput | Mapping[str, Any]) -> MachiningInput:
    """Validate and convert mapping/model inputs into a MachiningInput instance."""
    if isinstance(data, MachiningInput):
        return data
    if isinstance(data, Mapping):
        return MachiningInput.model_validate(dict(data))
    raise TypeError(f"Expected MachiningInput or mapping, got {type(data).__name__}.")


def _coerce_constraints(
    constraints: MachineConstraints | Mapping[str, Any] | None,
) -> MachineConstraints | None:
    """Validate and convert mapping/model constraints into a MachineConstraints instance."""
    if constraints is None or isinstance(constraints, MachineConstraints):
        return constraints
    if isinstance(constraints, Mapping):
        return MachineConstraints.model_validate(dict(constraints))
    raise TypeError(f"Expected MachineConstraints, mapping, or None, got {type(constraints).__name__}.")


def classify_metric_origins(metrics: SimulationMetrics) -> dict[str, list[str]]:
    """Group all metrics by origin: calculated, model_estimate, or unknown."""
    summary: dict[str, list[str]] = {
        ValueOrigin.CALCULATED.value: [],
        ValueOrigin.MODEL_ESTIMATE.value: [],
        ValueOrigin.UNKNOWN.value: [],
    }
    for field_name in SimulationMetrics.model_fields:
        item = getattr(metrics, field_name)
        if isinstance(item, MetricValue):
            summary[item.origin.value].append(field_name)
        else:
            summary[item.origin.value].append(field_name)
    return summary


def build_unmodelled_phenomena_notice(metrics: SimulationMetrics) -> str:
    """Generate an explicit disclaimer detailing any unmodelled physical phenomena."""
    unmodelled: list[str] = []
    if metrics.tool_wear_assessment.status == MetricStatus.UNAVAILABLE:
        unmodelled.append("tool wear / tool life")
    if metrics.thermal_risk_assessment.status == MetricStatus.UNAVAILABLE:
        unmodelled.append("cutting temperature / thermal risk")
    if metrics.vibration_risk_assessment.status == MetricStatus.UNAVAILABLE:
        unmodelled.append("vibration / chatter stability")

    if not unmodelled:
        return (
            "Conditional empirical threshold models were evaluated using user-supplied calibration "
            "data; absolute temperature fields, dynamic vibration spectra, and progressive flank "
            "wear remain outside this simplified steady-state model."
        )
    joined = ", ".join(unmodelled)
    return (
        f"Unmodelled phenomena notice: {joined} could NOT be accurately predicted because "
        "validated physics/empirical models and calibration data were not supplied. "
        "No synthetic or fabricated values were generated."
    )


def run_single_simulation(
    config: MachiningInput | Mapping[str, Any],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
) -> SimulationResult:
    """Execute deterministic engineering calculations and constraint checks for one setup."""
    validated_config = _coerce_machining_input(config)
    validated_constraints = _coerce_constraints(constraints)

    active_constraints, _ = resolve_active_constraints(validated_config, validated_constraints)
    metrics = compute_all_metrics(validated_config, active_constraints=active_constraints)
    validation = evaluate_constraints(
        validated_config,
        metrics,
        constraints=validated_constraints,
    )

    return SimulationResult(
        input_configuration=validated_config,
        active_constraints=validation.active_constraints,
        is_feasible=validation.is_feasible,
        metrics=metrics,
        constraint_violations=validation.constraint_violations,
        engineering_warnings=validation.engineering_warnings,
        missing_parameters=validation.missing_parameters,
        value_classification_summary=classify_metric_origins(metrics),
        unmodelled_phenomena_notice=build_unmodelled_phenomena_notice(metrics),
    )


def compute_metric_deltas(
    baseline_metrics: SimulationMetrics,
    proposed_metrics: SimulationMetrics,
) -> dict[str, MetricDelta]:
    """Compute absolute and percentage differences across all numeric metrics."""
    deltas: dict[str, MetricDelta] = {}
    for field_name in SimulationMetrics.model_fields:
        base_item = getattr(baseline_metrics, field_name)
        prop_item = getattr(proposed_metrics, field_name)
        if not isinstance(base_item, MetricValue) or not isinstance(prop_item, MetricValue):
            continue

        b_val = base_item.value
        p_val = prop_item.value
        if b_val is not None and p_val is not None:
            abs_diff = float(p_val - b_val)
            pct_diff: float | None = (
                float((abs_diff / b_val) * 100.0)
                if not math.isclose(b_val, 0.0, abs_tol=1e-15)
                else None
            )
            direction: Literal["increased", "decreased", "unchanged", "unavailable"]
            if math.isclose(abs_diff, 0.0, abs_tol=1e-12):
                direction = "unchanged"
            elif abs_diff > 0.0:
                direction = "increased"
            else:
                direction = "decreased"
        else:
            abs_diff = None
            pct_diff = None
            direction = "unavailable"

        deltas[field_name] = MetricDelta(
            metric=base_item.name,
            unit=base_item.unit,
            origin=prop_item.origin.value,
            baseline_value=b_val,
            proposed_value=p_val,
            absolute_difference=abs_diff,
            percentage_difference=pct_diff,
            direction=direction,
        )
    return deltas


def _derive_machine_fallback_constraints(baseline: MachiningInput) -> MachineConstraints:
    """Extract machine-level limits from baseline so proposed scenarios retain machine ceilings."""
    return MachineConstraints(
        machine_max_spindle_speed_rpm=baseline.machine_max_spindle_speed_rpm,
        machine_min_spindle_speed_rpm=baseline.machine_min_spindle_speed_rpm,
        machine_max_power_kw=baseline.machine_max_power_kw,
        machine_max_feed_rate_mm_min=baseline.machine_max_feed_rate_mm_min,
        calibrated_thermal_power_limit_kw=baseline.calibrated_thermal_power_limit_kw,
        calibrated_chatter_depth_limit_mm=baseline.calibrated_chatter_depth_limit_mm,
    )


def run_what_if_simulation(
    baseline_config: MachiningInput | Mapping[str, Any],
    proposed_config: MachiningInput | Mapping[str, Any],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
) -> WhatIfSimulationResult:
    """Compare a proposed configuration against a baseline without modifying the baseline."""
    baseline = _coerce_machining_input(baseline_config).model_copy(deep=True)
    proposed = _coerce_machining_input(proposed_config).model_copy(deep=True)
    parsed_constraints = _coerce_constraints(constraints)

    effective_machine_constraints = (
        parsed_constraints
        if parsed_constraints is not None
        else _derive_machine_fallback_constraints(baseline)
    )

    baseline_result = run_single_simulation(baseline, constraints=effective_machine_constraints)
    proposed_result = run_single_simulation(proposed, constraints=effective_machine_constraints)
    differences = compute_metric_deltas(baseline_result.metrics, proposed_result.metrics)

    notice = build_unmodelled_phenomena_notice(proposed_result.metrics)

    return WhatIfSimulationResult(
        baseline_configuration=baseline,
        proposed_configuration=proposed,
        active_constraints=proposed_result.active_constraints,
        baseline_is_feasible=baseline_result.is_feasible,
        proposed_is_feasible=proposed_result.is_feasible,
        baseline_metrics=baseline_result.metrics,
        proposed_metrics=proposed_result.metrics,
        differences=differences,
        constraint_violations={
            "baseline": baseline_result.constraint_violations,
            "proposed": proposed_result.constraint_violations,
        },
        engineering_warnings={
            "baseline": baseline_result.engineering_warnings,
            "proposed": proposed_result.engineering_warnings,
        },
        missing_parameters={
            "baseline": baseline_result.missing_parameters,
            "proposed": proposed_result.missing_parameters,
        },
        unmodelled_phenomena_notice=notice,
    )


def simulate_machine(
    input_data: MachiningInput | Mapping[str, Any],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """API-ready function returning a JSON-serializable single simulation dictionary."""
    result = run_single_simulation(input_data, constraints=constraints)
    return result.model_dump(mode="json")


def simulate_what_if(
    baseline_data: MachiningInput | Mapping[str, Any],
    proposed_data: MachiningInput | Mapping[str, Any],
    constraints: MachineConstraints | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """API-ready function returning a JSON-serializable what-if simulation comparison dictionary."""
    result = run_what_if_simulation(baseline_data, proposed_data, constraints=constraints)
    return result.model_dump(mode="json")
